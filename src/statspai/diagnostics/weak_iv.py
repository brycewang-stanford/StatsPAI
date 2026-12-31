"""
Modern weak instrument diagnostics.

Provides tests that remain valid even when instruments are weak,
addressing the limitations of the standard first-stage F-statistic.

Public API
----------
- ``anderson_rubin_test`` — Anderson-Rubin (1949) weak-IV-robust test
  and confidence set (by grid inversion).
- ``effective_f_test`` — Olea-Pflueger (2013) robust effective F with
  heteroskedasticity-robust variance. Reduces exactly to first-stage F
  under homoskedasticity and a single instrument.
- ``tF_critical_value`` — Lee et al. (2022, AER) tF adjusted critical
  value as a function of first-stage F; produces weak-IV-robust CIs
  that use the 2SLS t-ratio directly.

References
----------
Anderson, T.W. and Rubin, H. (1949).
"Estimation of the Parameters of a Single Equation in a Complete System
of Stochastic Equations."
*Annals of Mathematical Statistics*, 20(1), 46-63. [@anderson1949estimation]

Stock, J.H. and Yogo, M. (2005).
"Testing for Weak Instruments in Linear IV Regression."
In Andrews, D.W.K. and Stock, J.H. (eds), *Identification and Inference
for Econometric Models*. Cambridge University Press. [@stock2005testing]

Olea, J.L.M. and Pflueger, C. (2013).
"A Robust Test for Weak Instruments."
*Journal of Business & Economic Statistics*, 31(3), 358-369. [@olea2013robust]

Lee, D.S., McCrary, J., Moreira, M.J. and Porter, J. (2022).
"Valid t-ratio Inference for IV."
*American Economic Review*, 112(10), 3260-3290. [@lee2022valid]

Andrews, I., Stock, J.H. and Sun, L. (2019).
"Weak Instruments in Instrumental Variables Regression: Theory and
Practice." *Annual Review of Economics*, 11, 727-753. [@andrews2019weak]
"""

from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..core._call_record import records_call
from ..core._joint_wald import ROUNDING, wald_or_nan
from ..core._linalg import pinv as _pinv
from ..core._projection import group_sums, residualize
from ..exceptions import MethodIncompatibility

# ═══════════════════════════════════════════════════════════════════════
#  Internal helpers
# ═══════════════════════════════════════════════════════════════════════


def _partial_out(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Residuals from regressing columns of X on W."""
    if W.size == 0 or W.shape[1] == 0:
        return X
    return residualize(X, W)


def _prep_matrices(
    data: pd.DataFrame,
    y: str,
    endog: str,
    instruments: List[str],
    exog: Optional[List[str]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Return (Y, D, Z, W, n) as numpy arrays, dropping NA rows."""
    cols = [y, endog] + instruments + (exog or [])
    df = data[cols].dropna()
    n = len(df)
    Y = df[y].values.astype(float)
    D = df[endog].values.astype(float)
    Z = df[instruments].values.astype(float)
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1)
    if exog:
        W = np.column_stack([np.ones(n)] + [df[v].values.astype(float) for v in exog])
    else:
        W = np.ones((n, 1))
    return Y, D, Z, W, n


# ═══════════════════════════════════════════════════════════════════════
#  1. Olea-Pflueger (2013) effective F — HC-robust
# ═══════════════════════════════════════════════════════════════════════


def _as_name_list(spec: Optional[Union[str, List[str]]]) -> List[str]:
    """Normalise ``"a"`` / ``"a + b"`` / ``["a", "b"]`` to a list of names."""
    if spec is None:
        return []
    if isinstance(spec, str):
        return [t.strip() for t in spec.split("+") if t.strip()]
    return [str(t) for t in spec]


def _cluster_meat_multiway(
    Z: np.ndarray, resid: np.ndarray, frame: pd.DataFrame
) -> np.ndarray:
    """Cameron-Gelbach-Miller cluster meat ``sum_g s_g s_g'`` for scores ``Z*e``."""
    return _cluster_meat_scores(Z * resid[:, None], frame)


def _cluster_meat_scores(scores: np.ndarray, frame: pd.DataFrame) -> np.ndarray:
    """Cameron-Gelbach-Miller cluster meat for an arbitrary score matrix."""
    from itertools import combinations

    k = scores.shape[1]
    d = frame.shape[1]
    meat = np.zeros((k, k))
    for size in range(1, d + 1):
        sign = 1.0 if size % 2 == 1 else -1.0
        for cols in combinations(range(d), size):
            sub = frame.iloc[:, list(cols)]
            keys = (
                sub.iloc[:, 0]
                if size == 1
                else pd.MultiIndex.from_frame(sub.astype(object))
            )
            codes, uniques = pd.factorize(keys, sort=False)
            sums = group_sums(scores, codes, len(uniques))
            meat += sign * (sums.T @ sums)
    if d > 1:
        meat = 0.5 * (meat + meat.T)
        evals, evecs = np.linalg.eigh(meat)
        if np.any(evals < 0):
            meat = evecs @ np.diag(np.maximum(evals, 0.0)) @ evecs.T
    return meat


_MOP_TAUS = (0.05, 0.10, 0.20, 0.30)


def _mop_keff(W2: np.ndarray, x: float) -> float:
    """Effective degrees of freedom of the Patnaik approximation."""
    tr = float(np.trace(W2))
    lam_max = float(np.max(np.linalg.eigvalsh(0.5 * (W2 + W2.T))))
    return tr**2 * (1.0 + 2.0 * x) / (float(np.sum(W2 * W2)) + 2.0 * x * tr * lam_max)


def _mop_critical_value(W2: np.ndarray, x: float, alpha: float) -> Tuple[float, float]:
    """Critical value for the effective F and its ``K_eff``: the upper
    ``alpha`` point of a non-central chi-square with ``K_eff`` degrees of
    freedom and non-centrality ``x * K_eff``, divided by ``K_eff``."""
    k_eff = _mop_keff(W2, x)
    return float(stats.ncx2.ppf(1.0 - alpha, k_eff, x * k_eff) / k_eff), k_eff


def _mop_sup(fn: Any) -> float:
    """Supremum over the real line of a bounded, continuous ``fn``.

    The Nagar-bias ratios below tend to a limit as ``beta`` goes to plus or
    minus infinity and are often largest there, so the search runs over
    ``beta = tan(theta)`` on an even grid of angles, refines the best grid
    point locally and compares with the limits.
    """
    from scipy import optimize

    theta = np.linspace(-np.pi / 2, np.pi / 2, 2001)[1:-1]
    values = np.array([fn(float(np.tan(t))) for t in theta])
    best = int(np.argmax(values))
    lo, hi = theta[max(best - 1, 0)], theta[min(best + 1, len(theta) - 1)]
    res = optimize.minimize_scalar(
        lambda t: -fn(float(np.tan(t))),
        bounds=(float(lo), float(hi)),
        method="bounded",
        options={"xatol": 1e-12},
    )
    return float(max(values.max(), -res.fun, fn(1e9), fn(-1e9)))


def _mop_bias_bounds(
    W1: np.ndarray, W12: np.ndarray, W2: np.ndarray, omega: np.ndarray
) -> Dict[str, float]:
    """Worst-case Nagar bias of TSLS and LIML relative to the benchmark.

    With ``S1 = W1 - 2 b W12 + b^2 W2`` and ``S12 = W12 - b W2`` for a
    structural coefficient ``b``, the benchmark is
    ``sqrt(tr(S1) / tr(W2))`` and the Nagar bias in the direction of a unit
    vector ``c`` is

    * TSLS: ``[tr(S12) - 2 c'S12 c] / tr(W2)``
    * LIML: ``[tr(S12) - r tr(S1) - c'(2 S12 - r S1) c] / tr(W2)`` with
      ``r = s12 / s1``, ``s1 = w1 - 2 b w12 + b^2 w2`` and
      ``s12 = w12 - b w2`` from the reduced-form error covariance.

    The supremum over ``c`` is attained at an extreme eigenvector, and the
    one over ``b`` is found numerically.
    """
    tr2 = float(np.trace(W2))

    def tsls(beta: float) -> float:
        S1 = W1 - 2.0 * beta * W12 + beta**2 * W2
        S12 = W12 - beta * W2
        lam = np.linalg.eigvalsh(0.5 * (S12 + S12.T))
        t = float(np.trace(S12))
        return float(
            max(abs(t - 2.0 * lam[0]), abs(t - 2.0 * lam[-1]))
            / np.sqrt(float(np.trace(S1)) * tr2)
        )

    def liml(beta: float) -> float:
        S1 = W1 - 2.0 * beta * W12 + beta**2 * W2
        S12 = W12 - beta * W2
        s1 = omega[0, 0] - 2.0 * beta * omega[0, 1] + beta**2 * omega[1, 1]
        r = (omega[0, 1] - beta * omega[1, 1]) / s1
        lam = np.linalg.eigvalsh((S12 + S12.T) - r * S1)
        a = float(np.trace(S12)) - r * float(np.trace(S1))
        return float(
            max(abs(a - lam[0]), abs(a - lam[-1])) / np.sqrt(float(np.trace(S1)) * tr2)
        )

    return {"tsls": _mop_sup(tsls), "liml": _mop_sup(liml)}


def _effective_f(
    D: np.ndarray,
    Z: np.ndarray,
    W: np.ndarray,
    cluster_frame: Optional[pd.DataFrame],
    vcov: str,
    fe_dof: int = 0,
) -> Dict[str, Any]:
    """Effective and classical first-stage F of one endogenous regressor.

    ``W`` holds the included exogenous columns, the constant among them. For
    a fit with analytic weights all three arrays are scaled by ``sqrt(w)``,
    the constant too, with ``w`` averaging one.
    """
    n, k_z, k_w = len(D), Z.shape[1], W.shape[1]
    # Partial out controls from D and Z
    if k_w:
        D_t = _partial_out(D, W)
        Z_t = _partial_out(Z, W)
    else:
        D_t, Z_t = D, Z

    # First-stage OLS on residualized variables
    ZtZt = Z_t.T @ Z_t
    try:
        ZtZt_inv = np.linalg.inv(ZtZt)
    except np.linalg.LinAlgError:
        ZtZt_inv = _pinv(ZtZt)

    pi_hat = ZtZt_inv @ (Z_t.T @ D_t)
    eta_hat = D_t - Z_t @ pi_hat

    # Classical first-stage F (for comparison + classic path)
    rss_u = float(eta_hat @ eta_hat)
    df_resid = n - k_w - k_z - fe_dof
    sigma2_eta = rss_u / df_resid if df_resid > 0 else np.nan
    # Test H0: pi=0 via Wald form: F = pi' (Z_t'Z_t) pi / (k_z * sigma2)
    num = float(pi_hat @ ZtZt @ pi_hat)
    f_first = num / (k_z * sigma2_eta) if sigma2_eta > 0 else np.nan

    # HC meat: Omega_hat = sum_i eta_i^2 * z_i z_i'
    g_min = 0
    if cluster_frame is not None:
        omega_hat = _cluster_meat_multiway(Z_t, eta_hat, cluster_frame)
        g_min = min(
            int(cluster_frame.iloc[:, j].nunique())
            for j in range(cluster_frame.shape[1])
        )
        if df_resid > 0:
            omega_hat = omega_hat * ((g_min / max(g_min - 1, 1)) * ((n - 1) / df_resid))
    elif vcov == "classic":
        omega_hat = sigma2_eta * ZtZt
    elif vcov in ("HC0", "HC1"):
        # Σ η̂_i² z_i z_i' = Z' diag(η̂²) Z
        omega_hat = (Z_t * (eta_hat**2)[:, None]).T @ Z_t
        if vcov == "HC1" and df_resid > 0:
            omega_hat = omega_hat * (n / df_resid)
    else:
        raise ValueError(f"vcov must be 'classic', 'HC0', or 'HC1'; got {vcov!r}")

    # Olea-Pflueger F_eff = pi' (Z'Z) pi / tr(Omega * (Z'Z)^{-1})
    trace_term = float(np.trace(omega_hat @ ZtZt_inv))
    # Instruments constant within clusters leave a clustered variance of
    # rounding error, which is no variance; an exact first stage (all of the
    # residuals are rounding error) is for the caller to report.
    rounding = 0.0 if rss_u <= ROUNDING * num else ROUNDING * num
    f_eff = num / trace_term if trace_term > rounding else np.nan
    return {
        "F_eff": f_eff,
        "first_stage_F": f_first,
        "df_resid": df_resid,
        "ZtZ": ZtZt,
        "Z": Z_t,
        "resid": eta_hat,
        "g_min": g_min,
    }


@records_call("effective_f_test")
@accepts_aliases(vce="vcov")
def effective_f_test(
    data: pd.DataFrame,
    endog: str,
    instruments: List[str],
    exog: Optional[List[str]] = None,
    vcov: str = "HC1",
    absorb: Optional[Union[str, List[str]]] = None,
    cluster: Optional[Union[str, List[str]]] = None,
    *,
    y: Optional[str] = None,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Olea-Pflueger (2013) robust effective F statistic for weak instruments.

    Computes the heteroskedasticity-robust effective F that is a
    pre-test for the concentration parameter of the first stage. Under
    homoskedasticity (``vcov='classic'``) and a single instrument it
    reduces exactly to the standard first-stage F.

    Parameters
    ----------
    data : pd.DataFrame
    endog : str
        Endogenous regressor (single endogenous variable).
    instruments : list of str
        Excluded instruments.
    exog : list of str, optional
        Included exogenous controls (a constant is added automatically).
    vcov : {'HC0', 'HC1', 'classic'}, default 'HC1'
        Variance estimator for the first-stage residuals:

        - ``'classic'`` — homoskedastic; F_eff equals first-stage F.
        - ``'HC0'`` — White heteroskedasticity-robust.
        - ``'HC1'`` — HC0 with small-sample correction ``n/(n-k)``.

        Ignored when ``cluster`` is given.
    absorb : str or list of str, optional
        High-dimensional fixed effects to partial out of the endogenous
        regressor, the instruments and the controls before the first
        stage — the same residualisation ``sp.iv(absorb=...)`` performs,
        so the effective F describes the specification actually fitted.
        The absorbed degrees of freedom are charged to ``df_resid``.
    cluster : str or list of str, optional
        Cluster the first-stage moment variance. ``Omega`` becomes the
        (multiway, Cameron-Gelbach-Miller) cluster-sum meat with the
        ``ivreg2`` finite-sample factor ``G_min/(G_min-1) * (n-1)/(n-K)``.
        This is the right diagnostic whenever the second stage is
        clustered: heteroskedasticity-only F_eff routinely overstates
        instrument strength under within-cluster correlation.

    y : str, optional
        The outcome. Needed for the estimator-specific critical values:
        the worst-case bias of TSLS and of LIML depends on the reduced form
        as well as the first stage. Without it only the ``'simplified'``
        critical values are returned.
    alpha : float, default 0.05
        Level of the test of the null that the worst-case bias exceeds a
        fraction ``tau`` of the benchmark.

    Returns
    -------
    dict
        ``'F_eff'`` : Olea-Pflueger effective F.
        ``'first_stage_F'`` : Classical first-stage F (for comparison).
        ``'n_instruments'`` : Number of excluded instruments (``k_z``).
        ``'n_obs'`` : Sample size.
        ``'strength'`` : Interpretation string.
        ``'critical_values'`` : ``{'simplified': {tau: c}, 'tsls': {...},
        'liml': {...}}`` for ``tau`` in 5%, 10%, 20% and 30%. Reject weak
        instruments (bias above ``tau`` of the benchmark) when ``F_eff``
        exceeds ``c``. ``'simplified'`` uses the bound that holds for any
        estimator and data; ``'tsls'`` and ``'liml'`` use the worst-case
        Nagar bias computed from the data and are smaller. They are what
        Stata ``weakivtest`` prints, and agree with it to seven digits at
        5%, 10% and 20%. At 30% ``weakivtest`` uses ``x = 3.33`` where the
        definition gives ``1 / 0.3``; the exact value is used here.
        ``'effective_df'`` : the matching ``K_eff``, same layout.
        ``'worst_case_bias'`` : ``{'tsls': B, 'liml': B}`` (with ``y``).
        ``'stock_yogo_10pct'`` : 23.1. Despite the key, kept for
        compatibility, this is the Montiel Olea-Pflueger rule of thumb for
        ``tau = 10%`` (the largest ``'simplified'`` critical value over
        designs), not a Stock-Yogo value.

    Notes
    -----
    The formula (Andrews-Stock-Sun 2019, eq. 4.13) is

    .. math::

        F_{\\text{eff}} = \\frac{\\hat\\pi' (\\tilde Z' \\tilde Z)\\hat\\pi}
            {\\mathrm{tr}\\!\\left(\\hat\\Omega\\,(\\tilde Z' \\tilde Z)^{-1}\\right)}

    where :math:`\\tilde Z, \\tilde D` are residualized after partialling
    out the exogenous controls, :math:`\\hat\\pi` is the first-stage OLS
    coefficient vector, and :math:`\\hat\\Omega = \\sum_i \\hat\\eta_i^2
    \\tilde z_i \\tilde z_i'` is the HC meat.

    Under homoskedasticity :math:`\\hat\\Omega \\approx \\hat\\sigma_\\eta^2
    \\tilde Z'\\tilde Z`, so the trace collapses to :math:`k_z \\hat
    \\sigma_\\eta^2` and :math:`F_{\\text{eff}}` reduces to the
    first-stage F.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> z1 = rng.normal(size=n)
    >>> z2 = rng.normal(size=n)
    >>> u = rng.normal(size=n)
    >>> educ = 0.7 * z1 + 0.5 * z2 + 0.5 * u + rng.normal(size=n)
    >>> df = pd.DataFrame({
    ...     "wage": 1.0 + 0.4 * educ + u + rng.normal(size=n),
    ...     "educ": educ, "z1": z1, "z2": z2,
    ... })
    >>> res = sp.effective_f_test(df, endog='educ', instruments=['z1', 'z2'])
    >>> bool(res['F_eff'] > res['stock_yogo_10pct'])  # strong instruments
    True
    """
    # effective F does not need y; reuse prep helper with endog as both slots
    # but then extract D only (avoid duplicate-column pitfall by using a
    # dedicated path).
    absorb_terms = _as_name_list(absorb)
    cluster_names = _as_name_list(cluster)
    data, absorb_terms = _interacted_fe(data, absorb_terms)
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError(f"alpha must be in (0, 1); got {alpha!r}")
    cols = ([y] if y is not None else []) + [endog]
    cols += list(instruments) + list(exog or [])
    cols += absorb_terms + cluster_names
    cols = list(dict.fromkeys(cols))
    df = data[cols].dropna()
    n = len(df)
    D = df[endog].values.astype(float)
    Yv = df[y].values.astype(float) if y is not None else None
    Z = df[instruments].values.astype(float)
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1)
    if exog:
        W = np.column_stack([np.ones(n)] + [df[v].values.astype(float) for v in exog])
    else:
        W = np.ones((n, 1))
    k_z = Z.shape[1]
    k_w = W.shape[1]

    fe_dof = 0
    cluster_frame = df.loc[:, cluster_names] if cluster_names else None
    if absorb_terms:
        from ..fast.demean import demean as _demean

        lead = [D.reshape(-1, 1)] + ([Yv.reshape(-1, 1)] if Yv is not None else [])
        n_lead = len(lead)
        stacked = np.column_stack(lead + [Z, W[:, 1:]])
        stacked, info = _demean(stacked, df[absorb_terms], drop_singletons=True)
        keep = info.keep_mask
        n = int(info.n_kept)
        D = stacked[:, 0]
        if Yv is not None:
            Yv = stacked[:, 1]
        Z = stacked[:, n_lead : n_lead + k_z]
        W = stacked[:, n_lead + k_z :]
        if W.shape[1] == 0:
            W = np.zeros((n, 0))
        k_w = W.shape[1]
        if cluster_frame is not None:
            cluster_frame = cluster_frame.iloc[keep].reset_index(drop=True)
        # Same charge the estimator applies: fixed effects nested within a
        # clustering dimension are redundant, plus one for the constant.
        from ..inference._dof import absorbed_dof_charge

        fe_dof, _nested = absorbed_dof_charge(
            df[absorb_terms].iloc[keep].reset_index(drop=True),
            absorb_terms,
            list(info.n_fe),
            cluster_frame,
        )

    fs = _effective_f(D, Z, W, cluster_frame, vcov, fe_dof)
    f_eff, f_first, df_resid = fs["F_eff"], fs["first_stage_F"], fs["df_resid"]
    ZtZt, Z_t, eta_hat = fs["ZtZ"], fs["Z"], fs["resid"]
    if cluster_frame is not None:
        g_min = fs["g_min"]
        vcov = f"cluster({', '.join(cluster_names)})"

    # Interpretation
    if np.isnan(f_eff):
        strength = "undefined"
    elif f_eff >= 23.1:
        strength = "Strong (F_eff ≥ 23.1, Olea-Pflueger threshold)"
    elif f_eff >= 10:
        strength = "Moderate (10 ≤ F_eff < 23.1) — t-test may over-reject"
    else:
        strength = "WEAK (F_eff < 10) — use AR test or tF-adjusted inference"

    # ---- Montiel Olea-Pflueger critical values ----------------------------
    # Everything is expressed for instruments orthonormalised so that
    # Z'Z / n = I, in which W2 is the robust covariance of sqrt(n) * pi_hat.
    critical: Dict[str, Dict[float, float]] = {}
    k_eff_out: Dict[str, Dict[float, float]] = {}
    bias: Dict[str, float] = {}
    if np.isfinite(f_eff) and df_resid > 0:
        try:
            chol = np.linalg.cholesky(ZtZt / n)
            Zo = np.linalg.solve(chol, Z_t.T).T
        except np.linalg.LinAlgError:
            Zo = None
        if Zo is not None:
            rf_resid = None
            if Yv is not None:
                Y_t = _partial_out(Yv, W) if k_w else Yv
                rf_resid = Y_t - Zo @ (Zo.T @ Y_t / n)
            residuals = [eta_hat] if rf_resid is None else [rf_resid, eta_hat]
            scores = np.column_stack([Zo * r[:, None] for r in residuals])
            if cluster_frame is not None:
                meat = _cluster_meat_scores(scores, cluster_frame)
                meat = meat * ((g_min / max(g_min - 1, 1)) * ((n - 1) / df_resid))
            elif vcov == "classic":
                cov = np.atleast_2d(np.cov(np.vstack(residuals)) * (n - 1) / df_resid)
                meat = np.kron(cov, Zo.T @ Zo)
            else:
                meat = scores.T @ scores
                if vcov == "HC1":
                    meat = meat * (n / df_resid)
            Wfull = meat / n
            W2 = Wfull[-k_z:, -k_z:]
            x_values = {"simplified": 1.0}
            if rf_resid is not None:
                W1, W12 = Wfull[:k_z, :k_z], Wfull[:k_z, k_z:]
                omega_rf = np.atleast_2d(
                    np.cov(np.vstack([rf_resid, eta_hat])) * (n - 1) / df_resid
                )
                bias = _mop_bias_bounds(W1, W12, W2, omega_rf)
                x_values.update(bias)
            for name, bound in x_values.items():
                critical[name], k_eff_out[name] = {}, {}
                for tau in _MOP_TAUS:
                    c, k_eff = _mop_critical_value(W2, bound / tau, float(alpha))
                    critical[name][tau] = c
                    k_eff_out[name][tau] = k_eff

    return {
        "F_eff": float(f_eff) if not np.isnan(f_eff) else np.nan,
        "first_stage_F": float(f_first) if not np.isnan(f_first) else np.nan,
        "n_instruments": int(k_z),
        "n_obs": int(n),
        "vcov": vcov,
        "fe_dof": int(fe_dof),
        "strength": strength,
        "stock_yogo_10pct": 23.1,
        "critical_values": critical,
        "effective_df": k_eff_out,
        "worst_case_bias": bias,
        "alpha": float(alpha),
    }


# ═══════════════════════════════════════════════════════════════════════
#  2. Lee et al. (2022, AER) tF critical values
# ═══════════════════════════════════════════════════════════════════════

# LMMP (2022) 5 % tF critical values c_0.05(F), tabulated on sqrt(F) = 2.0,
# 2.1, ..., 10.3 (F = 4 ... 106.09). Transcribed from R ``ivDiag::tF``
# 1.0.6 (Lal, Lockhart, Xu & Zu), which carries the table verbatim; the
# transcription is asserted element-for-element against that function in
# tests/reference_parity/test_rd_iv_R_parity.py.
#
# Through 1.28.0 this module carried a different 24-row table indexed by F
# whose interior values were not LMMP's: c(10) was 3.16 where the table
# gives 3.44, c(15) 2.54 where it gives 2.87, and it returned 1.96 from
# F = 75 onward, contradicting its own docstring's 104.7 threshold. Every
# error was on the anti-conservative side.
_LMMP_SQRT_F: np.ndarray = 2.0 + 0.1 * np.arange(84)
_LMMP_C_05: np.ndarray = np.array(
    [
        18.66,
        9.74,
        7.37,
        6.18,
        5.43,
        4.92,
        4.54,
        4.25,
        4.01,
        3.82,
        3.65,
        3.51,
        3.39,
        3.29,
        3.19,
        3.11,
        3.03,
        2.97,
        2.91,
        2.85,
        2.8,
        2.75,
        2.71,
        2.67,
        2.63,
        2.6,
        2.57,
        2.54,
        2.51,
        2.48,
        2.46,
        2.43,
        2.41,
        2.39,
        2.37,
        2.35,
        2.33,
        2.32,
        2.3,
        2.29,
        2.27,
        2.26,
        2.24,
        2.23,
        2.22,
        2.21,
        2.2,
        2.19,
        2.17,
        2.16,
        2.16,
        2.15,
        2.14,
        2.13,
        2.12,
        2.11,
        2.1,
        2.1,
        2.09,
        2.08,
        2.08,
        2.07,
        2.06,
        2.06,
        2.05,
        2.04,
        2.04,
        2.03,
        2.03,
        2.02,
        2.02,
        2.01,
        2.01,
        2.0,
        2.0,
        1.99,
        1.99,
        1.99,
        1.98,
        1.98,
        1.97,
        1.97,
        1.97,
        1.96,
    ]
)

# LMMP (2022) 1 % tF critical values, their Table 3b (Table 3, Panel B, in
# print): first-stage F and c_0.01(F), rounded up by the authors.
# Transcribed from the manuscript of 16 February 2022 on McCrary's page. The
# table is checked against a computation of the critical value function from
# the algorithm of their Online Appendix B, which reproduces all 100 entries
# of this table and all 100 of the 5 % one:
# tests/reference_parity/test_tf_critical_value_parity.py.
# fmt: off
_LMMP_F_01: np.ndarray = np.array(
    [
        6.67, 6.673, 6.676, 6.679, 6.682, 6.685, 6.689, 6.693, 6.697, 6.701, 6.706,
        6.711, 6.717, 6.723, 6.729, 6.736, 6.743, 6.751, 6.759, 6.768, 6.778, 6.788,
        6.799, 6.811, 6.824, 6.837, 6.852, 6.867, 6.884, 6.901, 6.92, 6.941, 6.963,
        6.986, 7.011, 7.038, 7.066, 7.097, 7.129, 7.164, 7.202, 7.242, 7.285, 7.331,
        7.38, 7.432, 7.489, 7.549, 7.614, 7.683, 7.757, 7.836, 7.922, 8.013, 8.111,
        8.216, 8.329, 8.451, 8.581, 8.721, 8.872, 9.035, 9.21, 9.399, 9.603, 9.824,
        10.062, 10.32, 10.6, 10.904, 11.235, 11.595, 11.988, 12.418, 12.889, 13.407,
        13.979, 14.61, 15.312, 16.094, 16.969, 17.953, 19.067, 20.333, 21.783, 23.455,
        25.399, 27.68, 30.383, 33.624, 37.56, 42.416, 48.511, 56.324, 66.592, 80.502,
        100.069, 128.95, 174.37, 252.342,
    ]
)
_LMMP_C_01: np.ndarray = np.array(
    [
        91.097, 87.924, 84.862, 81.907, 79.054, 76.301, 73.644, 71.079, 68.604, 66.214,
        63.908, 61.683, 59.535, 57.461, 55.46, 53.529, 51.664, 49.865, 48.129, 46.453,
        44.835, 43.273, 41.766, 40.312, 38.908, 37.553, 36.245, 34.983, 33.765, 32.589,
        31.454, 30.358, 29.301, 28.281, 27.296, 26.345, 25.428, 24.542, 23.687, 22.863,
        22.066, 21.298, 20.556, 19.84, 19.149, 18.482, 17.839, 17.218, 16.618, 16.039,
        15.481, 14.942, 14.421, 13.919, 13.434, 12.966, 12.515, 12.079, 11.658, 11.252,
        10.86, 10.482, 10.117, 9.765, 9.425, 9.097, 8.78, 8.474, 8.179, 7.894, 7.619,
        7.354, 7.098, 6.851, 6.612, 6.382, 6.16, 5.945, 5.738, 5.538, 5.345, 5.159,
        4.98, 4.806, 4.639, 4.477, 4.321, 4.171, 4.026, 3.885, 3.75, 3.62, 3.494,
        3.372, 3.254, 3.141, 3.032, 2.926, 2.824, 2.726,
    ]
)
# fmt: on


def _tf_level(alpha: float) -> Optional[float]:
    """0.05 or 0.01 when ``alpha`` is that level, else ``None`` (no table)."""
    for level in (0.05, 0.01):
        if np.isclose(alpha, level, rtol=1e-5, atol=0.0):
            return level
    return None


def tF_critical_value(first_stage_F: float, alpha: float = 0.05) -> float:
    """
    Lee–McCrary–Moreira–Porter (2022, AER) tF adjusted critical value.

    Returns the adjusted two-sided t-ratio critical value ``c(F)`` such
    that ``|t| > c(F)`` is a valid 1 - ``alpha`` test of the 2SLS
    coefficient in the just-identified model, robust to weak instruments.

    Parameters
    ----------
    first_stage_F : float
        First-stage F statistic of the single excluded instrument,
        computed with the *same* variance estimator as the t-ratio it
        adjusts (the robust / cluster Wald F -- equal to the Olea-Pflueger
        effective F with one instrument). This is what ``ivDiag`` passes.
    alpha : float, default 0.05
        Significance level: ``0.05`` or ``0.01``, the two levels LMMP
        tabulate. R ``ivDiag`` has the 5% table only.

    Returns
    -------
    float
        Adjusted critical value, linearly interpolated in ``sqrt(F)`` on
        the LMMP table exactly as ``ivDiag::tF`` does. ``1.96`` once
        ``F >= 10.3**2 = 106.09``. ``inf`` below ``F = 4``, the first
        tabulated point: ``c(F)`` diverges as ``F`` falls to 3.84, so the
        tF interval is unbounded there and the Anderson-Rubin set is the
        inference to report. (``ivDiag`` instead clamps every ``F <= 4``
        to ``c(4) = 18.66``; the two agree from ``F = 4`` upward.)

        At ``alpha=0.01`` the value is linearly interpolated in ``F`` on
        LMMP's Table 3b, as they recommend: the function is convex, so the
        interpolated value is never too small. It is ``inf`` below
        ``F = 6.67`` and ``2.726`` from ``F = 252.342`` on. It does not
        fall to 2.576: LMMP show that at the 1% level no first-stage F is
        large enough for the usual critical value to be valid.

    Raises
    ------
    MethodIncompatibility
        If ``alpha`` is neither 0.05 nor 0.01 (a ``ValueError``).

    Examples
    --------
    >>> import statspai as sp
    >>> round(sp.tF_critical_value(10.0), 2)  # |t| must exceed 3.44 at F = 10
    3.44
    >>> sp.tF_critical_value(200.0)
    1.96
    >>> round(sp.tF_critical_value(10.0, alpha=0.01), 2)
    8.86

    References
    ----------
    lee2022valid, lal2024much
    """
    level = _tf_level(alpha)
    if level is None:
        raise MethodIncompatibility(
            "Only alpha=0.05 and alpha=0.01 are supported: LMMP 2022 tabulate "
            "the tF critical values at these two levels.",
            recovery_hint="At another level report the Anderson-Rubin set: "
            "sp.anderson_rubin_ci(..., level=...).",
            diagnostics={"alpha": alpha},
        )
    F = float(first_stage_F)
    if level == 0.01:
        if not np.isfinite(F) or F < _LMMP_F_01[0]:
            return float("inf")
        return float(np.interp(F, _LMMP_F_01, _LMMP_C_01))
    if not np.isfinite(F) or F < 4.0:
        return float("inf")
    root = np.sqrt(F)
    if root >= _LMMP_SQRT_F[-1]:
        return 1.96
    # ivDiag: pos.lower = max(which(F0.sqrt < F.sqrt)); weights are the
    # distances to the two neighbouring nodes.
    lo = int(np.searchsorted(_LMMP_SQRT_F, root, side="left")) - 1
    if lo < 0:  # root == 2.0 exactly
        return float(_LMMP_C_05[0])
    h1 = abs(root - _LMMP_SQRT_F[lo])
    h2 = abs(root - _LMMP_SQRT_F[lo + 1])
    return float((_LMMP_C_05[lo + 1] * h1 + _LMMP_C_05[lo] * h2) / (h1 + h2))


# ═══════════════════════════════════════════════════════════════════════
#  3. Anderson-Rubin test (1949) — weak-IV robust
# ═══════════════════════════════════════════════════════════════════════


def _bisect_ar(
    ar_f: Any, f_crit: float, reject_at: float, accept_at: float, iters: int = 60
) -> float:
    """Locate the AR-set boundary between a rejected and an accepted point."""
    lo, hi = reject_at, accept_at
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        val = ar_f(mid)
        if np.isfinite(val) and val < f_crit:
            hi = mid
        else:
            lo = mid
    return float(hi)


def _beta_se_scale(
    Y_t: np.ndarray,
    D_t: np.ndarray,
    Z_t: np.ndarray,
    ZtZt_inv: np.ndarray,
    beta: float,
    cluster_frame: Optional[pd.DataFrame],
    n: int,
) -> float:
    """A robust standard error for the 2SLS coefficient, for grid scaling.

    Only used to size the AR search window, so an approximation is fine;
    it falls back to the outcome's own scale if the first stage is
    degenerate.
    """
    if np.isnan(beta):
        return float(np.std(Y_t)) or 1.0
    d_hat = Z_t @ (ZtZt_inv @ (Z_t.T @ D_t))
    denom = float(d_hat @ D_t)
    if abs(denom) < 1e-12:
        return float(np.std(Y_t)) or 1.0
    resid = Y_t - beta * D_t
    if cluster_frame is not None:
        meat = _cluster_meat_multiway(d_hat.reshape(-1, 1), resid, cluster_frame)
        var = float(meat[0, 0]) / denom**2
    else:
        var = float(np.sum((d_hat * resid) ** 2)) / denom**2
    return float(np.sqrt(max(var, 0.0))) or 1.0


def _interacted_fe(data: pd.DataFrame, absorb_terms: List[str]) -> tuple:
    """Materialise ``a^b`` absorb terms as columns (as ``sp.iv(absorb=)`` does).

    Without this every ``a^b`` term raised ``KeyError`` here, so the
    Olea-Pflueger effective F of ``sp.iv(absorb="... + a^b")`` was replaced
    by an error string.
    """
    if not any("^" in t for t in absorb_terms):
        return data, absorb_terms
    from ..regression.iv import _materialise_interacted_fe

    return _materialise_interacted_fe(data, absorb_terms)


def _prep_matrices_absorbed(
    data: pd.DataFrame,
    y: str,
    endog: Union[str, List[str]],
    instruments: List[str],
    exog: Optional[List[str]],
    absorb_terms: List[str],
    cluster_names: List[str],
) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, Optional[pd.DataFrame], int
]:
    """``_prep_matrices`` plus optional FE absorption and a cluster frame.

    Returns ``(Y, D, Z, W, n, cluster_frame, fe_dof)``. With ``absorb_terms``
    the constant is dropped (the FE block spans it) and ``W`` holds only the
    residualised controls.
    """
    data, absorb_terms = _interacted_fe(data, list(absorb_terms))
    # ``endog`` may be a list (joint tests); D is then (n, p)
    endog_cols = [endog] if isinstance(endog, str) else list(endog)
    cols = [y] + endog_cols + list(instruments) + list(exog or [])
    cols += list(absorb_terms) + list(cluster_names)
    cols = list(dict.fromkeys(cols))
    df = data[cols].dropna()
    n = len(df)
    Y = df[y].to_numpy(dtype=float)
    D = df[endog_cols].to_numpy(dtype=float)
    p_endog = D.shape[1]
    Z = df[list(instruments)].to_numpy(dtype=float)
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1)
    n_x = len(exog or [])
    X = (
        df[list(exog)].to_numpy(dtype=float).reshape(n, n_x)
        if exog
        else np.zeros((n, 0))
    )
    cluster_frame = df.loc[:, cluster_names] if cluster_names else None

    if not absorb_terms:
        W = np.column_stack([np.ones(n), X]) if n_x else np.ones((n, 1))
        return (
            Y,
            D[:, 0] if isinstance(endog, str) else D,
            Z,
            W,
            n,
            cluster_frame,
            0,
        )

    from ..fast.demean import demean as _demean

    stacked = np.column_stack([Y.reshape(-1, 1), D, Z, X])
    stacked, info = _demean(stacked, df[absorb_terms], drop_singletons=True)
    keep = info.keep_mask
    n = int(info.n_kept)
    k_z = Z.shape[1]
    Y = stacked[:, 0]
    D = stacked[:, 1 : 1 + p_endog]
    if isinstance(endog, str):
        D = D[:, 0]
    Z = stacked[:, 1 + p_endog : 1 + p_endog + k_z]
    W = stacked[:, 1 + p_endog + k_z :]
    if cluster_frame is not None:
        cluster_frame = cluster_frame.iloc[keep].reset_index(drop=True)

    from ..inference._dof import absorbed_dof_charge

    fe_dof, _nested = absorbed_dof_charge(
        df[absorb_terms].iloc[keep].reset_index(drop=True),
        absorb_terms,
        list(info.n_fe),
        cluster_frame,
    )
    return Y, D, Z, W, n, cluster_frame, fe_dof


def _ar_statistic(
    Y_t: np.ndarray,
    D_t: np.ndarray,
    Z_t: np.ndarray,
    ZtZt_inv: np.ndarray,
    *,
    ar_key: str,
    hc_scale: np.ndarray,
    cluster_frame: Optional[pd.DataFrame],
    dof: int,
) -> Callable[..., float]:
    """The Anderson-Rubin statistic, in F form, as a function of ``beta``.

    The arrays are net of the included regressors; ``dof`` is ``n`` less the
    number of all exogenous variables (absorbed effects and instruments too).
    """
    n, df1 = Z_t.shape
    if cluster_frame is not None:
        g_min = min(
            int(cluster_frame.iloc[:, j].nunique())
            for j in range(cluster_frame.shape[1])
        )

    def _ar_f(b0: float, what: Optional[str] = None) -> float:
        """AR statistic at candidate beta = b0, as an F-form.

        NaN, as ivreg2 leaves it, when the instruments outnumber the clusters
        (their covariance is singular); ``what`` asks for a warning.
        """
        Y_adj = Y_t - b0 * D_t
        if ar_key != "classic":
            # Heteroskedasticity-robust Wald form on the reduced-form
            # coefficients: pi' V^-1 pi with V the EHW sandwich, which is
            # (Z'y)' [Z' diag(w e^2) Z]^-1 (Z'y).
            moment = Z_t.T @ Y_adj
            e_rf = Y_adj - Z_t @ (ZtZt_inv @ moment)
            omega = (Z_t * (hc_scale * e_rf**2)[:, None]).T @ Z_t
            return float(wald_or_nan(moment, omega, what) / df1)
        if cluster_frame is not None:
            # Wald form, as ivreg2 / ivreghdfe: the cluster meat is built
            # from the unrestricted reduced-form residual. Using Y_adj itself
            # (the score form) inflated the variance whenever the instrument
            # matters and disagreed with the reduced-form test (Web of Power
            # Table 4 col. 4: p = 0.068 against ivreghdfe's 0.0246).
            moment = Z_t.T @ Y_adj
            e_rf = Y_adj - Z_t @ (ZtZt_inv @ moment)
            omega = _cluster_meat_multiway(Z_t, e_rf, cluster_frame)
            omega = omega * ((g_min / max(g_min - 1, 1)) * ((n - 1) / max(dof, 1)))
            return float(wald_or_nan(moment, omega, what) / df1)
        # Regress Y_adj on Z_t; F test coefficients = 0
        # Numerator SS: Y_adj' P_Z_t Y_adj
        proj = Z_t @ (ZtZt_inv @ (Z_t.T @ Y_adj))
        num_ss = float(proj @ Y_adj)
        resid = Y_adj - proj
        rss = float(resid @ resid)
        if dof <= 0 or rss <= 0:
            return np.nan
        return float((num_ss / df1) / (rss / dof))

    return _ar_f


@records_call("anderson_rubin_test")
@accepts_aliases(vce="vcov")
def anderson_rubin_test(
    data: pd.DataFrame,
    y: str,
    endog: Union[str, List[str]],
    instruments: List[str],
    exog: Optional[List[str]] = None,
    h0: Union[float, List[float]] = 0,
    alpha: float = 0.05,
    vcov: str = "HC1",
    absorb: Optional[Union[str, List[str]]] = None,
    cluster: Optional[Union[str, List[str]]] = None,
    ar_vcov: str = "classic",
) -> Dict[str, Any]:
    """
    Anderson-Rubin (1949) test — size-correct under weak instruments.

    Tests H0: ``β_endog = h0`` and constructs a confidence set by
    inverting the test over a grid of candidate values. The AR test
    has correct size regardless of instrument strength and is the
    recommended inference procedure when ``F_eff < 10``.

    Parameters
    ----------
    data : pd.DataFrame
    y : str
        Outcome variable.
    endog : str or list of str
        Endogenous regressor(s). With a list of two or more, the test is
        the joint AR F test of ``beta = h0`` for all of them (at ``h0 = 0``
        Stata ``ivreg2``'s ``e(arf)``), in the same ``ar_vcov`` / ``cluster``
        / ``absorb`` forms; no confidence set, effective F or tF value is
        returned then (the AR set is a region in R^p -- use
        ``sp.weakrobust(..., project=[...])`` for intervals on single
        coefficients).
    instruments : list of str
        Excluded instruments.
    exog : list of str, optional
        Included exogenous controls.
    h0 : float or list of float, default 0
        Null hypothesis value for the endogenous coefficient(s): one per
        endogenous regressor, or one number used for all.
    alpha : float, default 0.05
        Significance level.
    vcov : {'HC0', 'HC1', 'classic'}, default 'HC1'
        Variance estimator used for the Olea-Pflueger effective F
        reported alongside AR (one endogenous regressor).
    absorb : str or list of str, optional
        High-dimensional fixed effects to partial out of ``y``, the
        endogenous regressor, the instruments and the controls before the
        test — the same residualisation ``sp.iv(absorb=...)`` performs.
    cluster : str or list of str, optional
        Cluster the AR statistic. Switches from the homoskedastic
        F-form to the (multiway) cluster-robust quadratic form
        ``(Z'e)' Omega^-1 (Z'e)`` with ``Omega`` the cluster-sum variance
        of the moment vector, referred to ``F(k_z, G-1)``. Without this,
        a panel AR test over-rejects exactly as a homoskedastic t-test
        would: the AR set is *not* automatically robust to serial
        correlation just because it is robust to weak instruments.
    ar_vcov : {'classic', 'HC0', 'HC1', 'HC2', 'HC3'}, default 'classic'
        Variance behind the AR statistic itself when ``cluster`` is not
        given. ``'classic'`` is the homoskedastic F of the regression of
        ``Y - b0 * D`` on the instruments (``ivmodel::AR.test``). The
        ``'HC*'`` choices make the test robust to heteroskedasticity: the
        statistic is the Wald test that the instruments have zero
        coefficients in that regression, with the Eicker-Huber-White
        covariance of the chosen type, divided by ``k_z`` and referred to
        ``F(k_z, n - k_w - k_z)``. With one instrument it is the square of
        the robust t-ratio of the instrument, the Fieller-Anderson-Rubin
        interval of randomized encouragement designs. Under
        heteroskedasticity the classic statistic is not size-correct even
        with strong instruments. ``'HC2'`` / ``'HC3'`` need the leverages
        and are not available with ``absorb``.

    Returns
    -------
    dict
        ``'ar_stat'`` : AR F statistic at ``h0``.
        ``'ar_df'`` : Degrees of freedom ``(k_z, n - k_w - k_z)``.
        ``'ar_pvalue'`` : P-value of AR test at ``h0``.
        ``'ar_ci'`` : ``(low, high)`` hull of the AR confidence set.
        ``'ar_set'`` : the intervals that make up the set (two when it is
            the outside of an interval; empty list when nothing is accepted).
        ``'ar_ci_disjoint'`` : whether the set has more than one piece.
        ``'ar_vcov'`` : variance behind the AR statistic (``'classic'``,
            an ``'HC*'`` type, or ``'cluster'``).
        ``'beta_2sls'`` : 2SLS point estimate.
        ``'first_stage_F'`` : Classical first-stage F.
        ``'effective_F'`` : Olea-Pflueger robust F_eff.
        ``'tF_critical_value'`` : Lee et al. (2022) adjusted
            two-sided critical value at the effective F. ``None`` if
            ``alpha`` is neither 0.05 nor 0.01, or there is more than one
            instrument.
        ``'strength'`` : Instrument-strength interpretation.
        ``'interpretation'`` : Human-readable summary.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> z1 = rng.normal(size=n)
    >>> z2 = rng.normal(size=n)
    >>> u = rng.normal(size=n)
    >>> educ = 0.7 * z1 + 0.5 * z2 + 0.5 * u + rng.normal(size=n)
    >>> df = pd.DataFrame({
    ...     "wage": 1.0 + 0.4 * educ + u + rng.normal(size=n),
    ...     "educ": educ, "z1": z1, "z2": z2,
    ... })
    >>> result = sp.anderson_rubin_test(df, y='wage', endog='educ',
    ...                                 instruments=['z1', 'z2'])
    >>> bool(0.0 <= result['ar_pvalue'] <= 1.0)
    True

    Notes
    -----
    Under H0: ``β = β₀``, regress ``Y - β₀·D`` on ``Z`` and ``W``. The
    F-test on ``Z`` gives the AR statistic. The confidence set is
    constructed by collecting all ``β₀`` values not rejected at level
    ``alpha``. If the AR set is unbounded on one or both sides, the
    returned ``(low, high)`` will be ``±inf`` accordingly.
    """
    absorb_terms = _as_name_list(absorb)
    cluster_names = _as_name_list(cluster)
    ar_key = str(ar_vcov).upper()
    if ar_key in ("CLASSIC", "CLASSICAL", "IID", "NONROBUST"):
        ar_key = "classic"
    if ar_key not in ("classic", "HC0", "HC1", "HC2", "HC3"):
        raise MethodIncompatibility(
            f"ar_vcov must be 'classic', 'HC0', 'HC1', 'HC2' or 'HC3'; got "
            f"{ar_vcov!r}."
        )
    if ar_key != "classic" and cluster_names:
        raise MethodIncompatibility(
            "ar_vcov and cluster are alternatives: the clustered AR statistic "
            "is already robust to heteroskedasticity.",
            recovery_hint="Drop ar_vcov, or drop cluster.",
        )
    if ar_key in ("HC2", "HC3") and absorb_terms:
        raise MethodIncompatibility(
            f"ar_vcov={ar_vcov!r} needs the leverages of the full design, "
            "which are not available after absorbing fixed effects.",
            recovery_hint="Use ar_vcov='HC1' with absorb.",
        )
    if not isinstance(endog, str):
        endog_list = [str(e) for e in endog]
        if len(endog_list) != 1:
            from ._weakiv_multi import ar_joint

            return ar_joint(
                data,
                y,
                endog_list,
                list(instruments),
                exog,
                h0=h0,
                alpha=alpha,
                ar_key=ar_key,
                absorb_terms=absorb_terms,
                cluster_names=cluster_names,
            )
        endog = endog_list[0]
    if np.ndim(h0) > 0:
        h0_arr = np.asarray(h0, dtype=float).reshape(-1)
        if h0_arr.size != 1:
            raise MethodIncompatibility(
                f"h0 has {h0_arr.size} values for one endogenous regressor.",
                recovery_hint="Pass a single number as h0.",
            )
        h0 = float(h0_arr[0])
    Y, D, Z, W, n, cluster_frame, fe_dof = _prep_matrices_absorbed(
        data, y, endog, instruments, exog, absorb_terms, cluster_names
    )
    k_z = Z.shape[1]
    k_w = W.shape[1]

    # ── Effective F (robust) ────────────────────────────────────────
    f_result = effective_f_test(
        data,
        endog,
        instruments,
        exog,
        vcov=vcov,
        absorb=absorb_terms or None,
        cluster=cluster_names or None,
    )
    f_first = f_result["first_stage_F"]
    f_eff = f_result["F_eff"]

    # ── 2SLS point estimate ─────────────────────────────────────────
    D_t = _partial_out(D, W)
    Z_t = _partial_out(Z, W)
    Y_t = _partial_out(Y, W)
    ZtZt = Z_t.T @ Z_t
    try:
        ZtZt_inv = np.linalg.inv(ZtZt)
    except np.linalg.LinAlgError:
        ZtZt_inv = _pinv(ZtZt)
    pi_hat = ZtZt_inv @ (Z_t.T @ D_t)
    D_hat = Z_t @ pi_hat
    denom_2sls = float(D_hat @ D_t)
    beta_2sls = float(D_hat @ Y_t / denom_2sls) if abs(denom_2sls) > 1e-12 else np.nan

    # ── AR statistic at h0 ──────────────────────────────────────────
    df1 = k_z
    df2 = n - k_w - k_z - fe_dof
    g_min = 0  # number of clusters in the smallest dimension (clustered only)
    if cluster_frame is not None:
        g_min = min(
            int(cluster_frame.iloc[:, j].nunique())
            for j in range(cluster_frame.shape[1])
        )
        # Cluster-robust AR is referred to F(k_z, G-1), the usual
        # cluster-count-driven reference distribution.
        df2 = g_min - 1

    if ar_key in ("HC2", "HC3"):
        # leverage of the full design [W, Z] = that of W plus that of M_W Z
        q_w = np.linalg.qr(W)[0]
        lev = np.sum(q_w**2, axis=1) + np.einsum("ij,jk,ik->i", Z_t, ZtZt_inv, Z_t)
        hc_scale = 1.0 / (1.0 - lev) if ar_key == "HC2" else 1.0 / (1.0 - lev) ** 2
    elif ar_key == "HC1":
        hc_scale = np.full(n, n / max(n - k_w - k_z - fe_dof, 1))
    else:
        hc_scale = np.ones(n)

    _ar_f = _ar_statistic(
        Y_t,
        D_t,
        Z_t,
        ZtZt_inv,
        ar_key=ar_key,
        hc_scale=hc_scale,
        cluster_frame=cluster_frame,
        dof=n - k_w - k_z - fe_dof,
    )

    ar_f = _ar_f(
        float(np.asarray(h0, dtype=float).reshape(-1)[0]),
        "sp.anderson_rubin_test: the AR F (and its confidence set)",
    )
    ar_p = float(stats.f.sf(ar_f, df1, df2)) if not np.isnan(ar_f) else np.nan

    # ── AR confidence set via grid inversion ────────────────────────
    f_crit = stats.f.ppf(1 - alpha, df1, max(df2, 1))
    # Scale the search to the coefficient's own standard error. A fixed
    # +/-5 span with 401 nodes quantises the endpoints at 0.025, which is
    # larger than the entire estimate in a policy-index regression -- the
    # returned "confidence set" was then pure grid artefact.
    se_scale = _beta_se_scale(Y_t, D_t, Z_t, ZtZt_inv, beta_2sls, cluster_frame, n)
    if not np.isnan(beta_2sls):
        center = beta_2sls
        spread = max(200.0 * se_scale, 10.0 * abs(beta_2sls), 1e-8)
    else:
        center, spread = 0.0, max(200.0 * se_scale, 10.0)

    grid = np.linspace(center - spread, center + spread, 2001)
    fvals = np.array([_ar_f(b) for b in grid])
    accept = np.isfinite(fvals) & (fvals < f_crit)
    if accept.any():
        idx = np.flatnonzero(accept)
        lo_edge = idx[0] == 0
        hi_edge = idx[-1] == len(grid) - 1
        lo, hi = float(grid[idx[0]]), float(grid[idx[-1]])
        # Refine each endpoint by bisection between the last rejected and
        # the first accepted node, so the reported bound is exact to ~1e-4
        # of a standard error rather than to one grid step.
        if not lo_edge:
            lo = _bisect_ar(_ar_f, f_crit, float(grid[idx[0] - 1]), lo)
        if not hi_edge:
            hi = _bisect_ar(_ar_f, f_crit, float(grid[idx[-1] + 1]), hi)
        ar_ci = (-np.inf if lo_edge else lo, np.inf if hi_edge else hi)
        # A gap inside the accepted region means the AR set is a union of
        # intervals (or the complement of one) -- report it rather than
        # silently returning the convex hull.
        ar_disjoint = bool(np.any(np.diff(idx) > 1))
        ar_set = []
        for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            i, j = int(run[0]), int(run[-1])
            p_lo, p_hi = float(grid[i]), float(grid[j])
            ar_set.append(
                (
                    (
                        -np.inf
                        if i == 0
                        else _bisect_ar(_ar_f, f_crit, float(grid[i - 1]), p_lo)
                    ),
                    (
                        np.inf
                        if j == len(grid) - 1
                        else _bisect_ar(_ar_f, f_crit, float(grid[j + 1]), p_hi)
                    ),
                )
            )
    else:
        ar_ci = (np.nan, np.nan)
        ar_disjoint = False
        ar_set = []

    # ── tF critical value (just-identified, alpha = 0.05 or 0.01) ─────────────
    # Indexed by the effective F -- the first-stage Wald F under the same
    # variance estimator as the t-ratio being adjusted -- as R ivDiag does.
    # Through 1.28.0 this used the homoskedastic F and was also reported
    # for over-identified models, where the tF procedure is not defined.
    if k_z == 1 and _tf_level(alpha) is not None and not np.isnan(f_eff):
        tF_c = tF_critical_value(f_eff, alpha=alpha)
    else:
        tF_c = None

    return {
        "ar_stat": float(ar_f) if not np.isnan(ar_f) else np.nan,
        "ar_df": (df1, df2),
        "ar_pvalue": ar_p,
        "ar_ci": ar_ci,
        "ar_ci_disjoint": ar_disjoint,
        "ar_set": ar_set,
        "ar_vcov": "cluster" if cluster_frame is not None else ar_key,
        "beta_2sls": beta_2sls,
        "first_stage_F": f_first,
        "first_stage_f": f_first,
        "effective_F": f_eff,
        "effective_f": f_eff,
        "tF_critical_value": tF_c,
        "n_instruments": k_z,
        "strength": f_result["strength"],
        "interpretation": (
            f"First-stage F = {f_first:.2f}, Effective F = {f_eff:.2f}. "
            f"{f_result['strength']}. "
            f"AR test at h0={h0}: F({df1},{df2}) = {ar_f:.2f}, p = {ar_p:.4f}. "
            f"AR {100 * (1 - alpha):g}% CI: [{ar_ci[0]:.4f}, {ar_ci[1]:.4f}]. "
            + (
                f"LMMP tF critical value (F_eff = {f_eff:.1f}): {tF_c:.2f} "
                f"(vs. naive {stats.norm.ppf(1 - alpha / 2):.3g})."
                if tF_c is not None
                else ""
            )
        ),
    }


# ═══════════════════════════════════════════════════════════════════════
#  4. Unified weak-IV-robust panel — Stata `estat weakrobust` equivalent
# ═══════════════════════════════════════════════════════════════════════


class WeakRobustResult(ResultProtocolMixin):
    """Container holding the unified weak-IV-robust panel.

    Returned by :func:`sp.weakrobust`. Supports dict-style lookup
    (``panel["effective_F"]``), ``.get()``, ``.to_dict()``,
    ``.to_frame()`` (Stata-style single table) and ``.summary()``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> z1 = rng.normal(size=n)
    >>> z2 = rng.normal(size=n)
    >>> u = rng.normal(size=n)
    >>> educ = 0.7 * z1 + 0.5 * z2 + 0.5 * u + rng.normal(size=n)
    >>> df = pd.DataFrame({
    ...     "wage": 1.0 + 0.4 * educ + u + rng.normal(size=n),
    ...     "educ": educ, "z1": z1, "z2": z2,
    ... })
    >>> panel = sp.weakrobust(df, y="wage", endog="educ",
    ...                       instruments=["z1", "z2"],
    ...                       clr_simulations=2000, grid_size=101,
    ...                       random_state=0)
    >>> type(panel).__name__
    'WeakRobustResult'
    >>> panel.endog
    'educ'
    >>> "effective_F" in panel.to_dict()
    True
    """

    def __init__(
        self,
        data: Dict[str, Any],
        endog: Union[str, List[str]],
        instruments: List[str],
        n: int,
        h0: Any,
        alpha: float,
    ):
        self._data = data
        self.endog = endog
        self.instruments = list(instruments)
        self.n = int(n)
        h0_arr = np.atleast_1d(np.asarray(h0, dtype=float)).reshape(-1)
        self.h0 = float(h0_arr[0]) if h0_arr.size == 1 else h0_arr.tolist()
        self.alpha = float(alpha)

    def _h0_label(self) -> str:
        h0 = self._data.get("h0")
        if isinstance(h0, dict):
            return ", ".join(f"{k}={v:g}" for k, v in h0.items())
        return f"β={self.h0:g}"

    def _weakiv_rows(self) -> List[tuple]:
        d = self._data
        lab = self._h0_label()
        rows: List[tuple] = []
        if d.get("first_stage_F") is not None:
            rows.append(("First-stage F (classical)", d["first_stage_F"], None, None))
            rows.append(("Olea–Pflueger effective F", d["effective_F"], None, None))
        rows.append(
            ("Kleibergen–Paap rk LM", d["kp_rk_lm"], d["kp_rk_lm_pvalue"], None)
        )
        rows.append(("Kleibergen–Paap rk Wald F", d["kp_rk_f"], None, None))
        rows.append((f"CLR at {lab}", d["clr_stat"], d["clr_pvalue"], d.get("clr_ci")))
        rows.append(
            (f"K chi2({d['k_df']}) at {lab}", d["k_stat"], d["k_pvalue"], d.get("k_ci"))
        )
        if d.get("j_stat") is not None:
            rows.append(
                (f"J chi2({d['j_df']}) at {lab}", d["j_stat"], d["j_pvalue"], None)
            )
            rows.append(
                (f"K-J (kwt={d['kwt']:g}) at {lab}", None, d["kj_pvalue"], None)
            )
        rows.append(
            (
                f"AR chi2({d['ar_df']}) at {lab}",
                d["ar_stat"],
                d["ar_pvalue"],
                d.get("ar_ci"),
            )
        )
        rows.append(
            (
                f"rk (CLR conditioning) chi2({d['rk_df']})",
                d["rk_stat"],
                d["rk_pvalue"],
                None,
            )
        )
        for key, title in (
            ("subset_ar", "Subset AR"),
            ("projection_ar", "Projection AR"),
        ):
            for nm, b in (d.get(key) or {}).items():
                rows.append(
                    (
                        f"{title} chi2({b['df']}) {nm}={b['h0']:g}",
                        b["stat"],
                        b["pvalue"],
                        b["ci"],
                    )
                )
        return rows

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def to_dict(self) -> Dict[str, Any]:
        return dict(self._data)

    def to_frame(self) -> pd.DataFrame:
        """Return the Stata-style single-table summary."""
        if self._data.get("convention") == "weakiv":
            return pd.DataFrame(
                self._weakiv_rows(), columns=["statistic", "value", "p_value", "CI"]
            )
        rows = []
        d = self._data
        # Strength diagnostics
        rows.append(("First-stage F (classical)", d["first_stage_F"], None, None))
        rows.append(("Olea–Pflueger effective F", d["effective_F"], None, None))
        if d.get("kp_rk_lm") is not None:
            rows.append(
                ("Kleibergen–Paap rk LM", d["kp_rk_lm"], d["kp_rk_lm_pvalue"], None)
            )
            rows.append(("Kleibergen–Paap rk Wald F", d["kp_rk_f"], None, None))
        # Weak-IV-robust inference under H0
        rows.append(
            (
                f"Anderson–Rubin at β={self.h0:g}",
                d["ar_stat"],
                d["ar_pvalue"],
                d["ar_ci"],
            )
        )
        if d.get("clr_stat") is not None:
            rows.append(
                (
                    f"Moreira CLR at β={self.h0:g}",
                    d["clr_stat"],
                    d["clr_pvalue"],
                    d.get("clr_ci"),
                )
            )
        if d.get("k_stat") is not None:
            rows.append(
                (
                    f"Kleibergen K at β={self.h0:g}",
                    d["k_stat"],
                    d["k_pvalue"],
                    d.get("k_ci"),
                )
            )
        return pd.DataFrame(rows, columns=["statistic", "value", "p_value", "CI"])

    def _weakiv_summary(self) -> str:
        d = self._data
        endog = self.endog if isinstance(self.endog, str) else ", ".join(self.endog)
        lines = [
            "Weak-IV-robust diagnostic panel  (sp.weakrobust, weakiv LM form)",
            "=" * 72,
            f"  endog        : {endog}",
            f"  instruments  : {', '.join(self.instruments)}",
            f"  N            : {self.n}"
            + (f"   clusters: {d['n_clusters']}" if d.get("n_clusters") else ""),
            f"  H0           : {self._h0_label()}",
            f"  variance     : {d['test_vcov']}",
            "-" * 72,
        ]
        for name, val, pv, ci in self._weakiv_rows():
            txt = f"  {name:<40s}"
            txt += f" {val:10.4f}" if val is not None else " " * 11
            if pv is not None:
                txt += f"   p = {pv:.4f}"
            lines.append(txt)
            if ci is not None:
                lines.append(
                    f"  {'':<40s} {100 * (1 - self.alpha):g}% set hull "
                    f"[{ci[0]:.4f}, {ci[1]:.4f}]"
                )
        for test in ("ar", "k", "clr"):
            st = d.get(f"{test}_set")
            if st is not None and len(st) > 1:
                parts = " U ".join(f"[{a:.4f}, {b:.4f}]" for a, b in st)
                lines.append(f"  {test.upper()} set: {parts}")
        lines.append("=" * 72)
        return "\n".join(lines)

    def summary(self) -> str:
        if self._data.get("convention") == "weakiv":
            return self._weakiv_summary()
        d = self._data
        lines = [
            "Weak-IV-robust diagnostic panel  (sp.weakrobust)",
            "=" * 60,
            f"  endog        : {self.endog}",
            f"  instruments  : {', '.join(self.instruments)}",
            f"  N            : {self.n}",
            f"  H0: β        : {self.h0:g}",
            f"  α            : {self.alpha}",
            "-" * 60,
            "Strength:",
            f"  First-stage F (classical)   : {d['first_stage_F']:10.4f}",
            f"  Olea–Pflueger effective F   : {d['effective_F']:10.4f}",
        ]
        if d.get("kp_rk_lm") is not None:
            lines += [
                f"  Kleibergen–Paap rk LM       : {d['kp_rk_lm']:10.4f}"
                f"   p = {d['kp_rk_lm_pvalue']:.4f}",
                f"  Kleibergen–Paap rk Wald F   : {d['kp_rk_f']:10.4f}",
            ]
        lines += [
            "Weak-IV-robust tests under H0:",
            f"  Anderson–Rubin F            : {d['ar_stat']:10.4f}"
            f"   p = {d['ar_pvalue']:.4f}",
            f"  AR  {100 * (1 - self.alpha):g}% CI                  : "
            f"[{d['ar_ci'][0]:.4f}, {d['ar_ci'][1]:.4f}]",
        ]
        if d.get("clr_stat") is not None:
            lines.append(
                f"  Moreira CLR                 : {d['clr_stat']:10.4f}"
                f"   p = {d['clr_pvalue']:.4f}"
            )
            if d.get("clr_ci") is not None:
                lines.append(
                    f"  CLR {100 * (1 - self.alpha):g}% CI                  : "
                    f"[{d['clr_ci'][0]:.4f}, {d['clr_ci'][1]:.4f}]"
                )
        if d.get("k_stat") is not None:
            lines.append(
                f"  Kleibergen K                : {d['k_stat']:10.4f}"
                f"   p = {d['k_pvalue']:.4f}"
            )
            if d.get("k_ci") is not None:
                lines.append(
                    f"  K   {100 * (1 - self.alpha):g}% CI                  : "
                    f"[{d['k_ci'][0]:.4f}, {d['k_ci'][1]:.4f}]"
                )
        for test in ("ar", "clr", "k"):
            pieces = d.get(f"{test}_set") or []
            if len(pieces) > 1:
                parts = " U ".join(f"[{a:.4f}, {b:.4f}]" for a, b in pieces)
                lines.append(
                    f"  {test.upper()} set (the CI above is its hull): {parts}"
                )
        if d.get("tF_critical_value") is not None:
            lines.append(
                f"  Lee-McCrary-Moreira-Porter tF crit. value    : "
                f"{d['tF_critical_value']:.4f}"
            )
        lines.append("=" * 60)
        return "\n".join(lines)

    def __repr__(self) -> str:  # pragma: no cover
        return self.summary()


def _warn_part_failed(what: str, key: str, exc: Exception) -> None:
    """Say that one part of ``sp.weakrobust`` could not be computed."""
    import warnings

    from ..exceptions import StatsPAIWarning

    warnings.warn(
        f"{what} could not be computed: {exc} (also in '{key}'). "
        "The other diagnostics are returned.",
        StatsPAIWarning,
        stacklevel=3,
    )


@records_call("weakrobust")
@accepts_aliases(vce="vcov", seed="random_state")
def weakrobust(
    data: pd.DataFrame,
    y: str,
    endog: Union[str, List[str]],
    instruments: List[str],
    exog: Optional[List[str]] = None,
    *,
    h0: Union[float, List[float]] = 0.0,
    alpha: float = 0.05,
    vcov: str = "HC1",
    include_clr: bool = True,
    include_k: bool = True,
    clr_simulations: int = 20_000,
    grid_size: int = 401,
    random_state: Optional[int] = None,
    clr_method: str = "exact",
    cluster: Optional[Union[str, List[str]]] = None,
    test_vcov: Optional[str] = None,
    subset: Optional[Union[str, List[str]]] = None,
    project: Optional[Union[str, List[str]]] = None,
) -> "WeakRobustResult":
    """
    Stata-style unified weak-instrument-robust diagnostic panel.

    Bundles in a single call:

    1. **Classical first-stage F** and **Olea–Pflueger (2013) effective F**
       — instrument-strength pre-tests.
    2. **Kleibergen–Paap (2006) rk LM and Wald F** — rank test of the
       reduced form, heteroskedasticity-robust Cragg-Donald analogue.
    3. **Anderson–Rubin (1949)** F test of ``H0: β_endog = h0`` and its
       weak-IV-robust confidence set.
    4. **Moreira (2003) Conditional LR (CLR)** test and CLR confidence
       set by grid inversion (uniformly most powerful invariant for a
       single endogenous regressor).
    5. **Kleibergen (2002) K** score test and K confidence set.
    6. **Lee–McCrary–Moreira–Porter (2022) tF** adjusted critical value.

    This entry point is the Python analogue of Stata 19's
    ``ivregress 2sls; estat weakrobust`` and ``weakiv`` / ``ivreg2`` in
    Stata 17+, unifying tools that are scattered across ``ivmodel`` (R),
    ``linearmodels`` (Python), and the user-written packages ``weakiv``,
    ``rivtest`` (Stata).

    Parameters
    ----------
    data : DataFrame
    y : str
        Outcome.
    endog : str or list of str
        Endogenous regressor(s). With two or more the tests are joint tests
        of ``beta = h0`` in Stata ``weakiv``'s form (see Notes);
        ``subset=`` / ``project=`` give intervals for single coefficients.
    instruments : list of str
        Excluded instruments.
    exog : list of str, optional
        Included exogenous controls. An intercept is always added.
    h0 : float or list of float, default 0.0
        Null value(s) for the endogenous coefficient(s): one per endogenous
        regressor, or one number used for all. All under-H0 tests (AR, CLR,
        K) are evaluated at ``beta = h0``.
    alpha : float, default 0.05
        Significance level for the robust confidence sets.
    vcov : {'HC0', 'HC1', 'classic', 'cluster'}, default 'HC1'
        Used by the Olea–Pflueger effective F. ``'cluster'`` (with
        ``cluster=``) also makes the weak-IV-robust tests cluster-robust,
        i.e. it implies ``test_vcov='cluster'``.
    include_clr : bool, default True
        Also run the CLR test and invert it for a CLR confidence set.
    include_k : bool, default True
        Also run the Kleibergen K score test and K confidence set.
    clr_simulations : int, default 20 000
        Monte-Carlo draws for the CLR null distribution; used only with
        ``clr_method='simulate'``.
    grid_size : int, default 401
        Grid resolution used by AR/CLR/K confidence-set inversion.
    random_state : int, optional
    clr_method : {'exact', 'simulate'}, default 'exact'
        How the CLR conditional null distribution is evaluated.
        ``'exact'`` integrates it numerically (the closed form R
        ``ivmodel::CLR`` and Stata ``weakiv`` use), making the CLR
        p-value and set deterministic. ``'simulate'`` is the pre-1.29
        Monte-Carlo version. Used by the ``'ivmodel'`` convention only.
    cluster : str, optional
        Cluster variable for the weak-IV-robust tests (one-way, as Stata
        ``weakiv ..., cluster()``); implies ``test_vcov='cluster'``. The
        effective F is clustered on it too.
    test_vcov : {'classic', 'robust', 'cluster'}, optional
        Variance behind the AR / K / J / CLR tests, in Stata ``weakiv``'s
        form (see Notes). ``'robust'`` is heteroskedasticity-robust
        (``weakiv ..., robust``). Default: ``'cluster'`` when ``cluster`` is
        given, else ``'classic'``; leaving it unset with one endogenous
        regressor and no ``cluster`` keeps the ``ivmodel`` convention.
    subset : str or list of str, optional
        With several endogenous regressors: names whose coefficient gets a
        subset AR test (``weakiv ..., subset()``) at its ``h0`` value and a
        confidence set, the other coefficients concentrated out by LIML.
        Referred to ``chi2(k - p + 1)``. i.i.d. errors only, as in Stata.
    project : str or list of str, optional
        With several endogenous regressors: names whose coefficient gets
        the projection of the joint AR set (``weakiv ..., project()``):
        ``b1`` is in the set if *some* value of the other coefficients is
        not rejected by the joint AR test, ``chi2(k)``. Conservative.
        Computed in closed form (LIML root) over the whole real line, where
        Stata searches a user-bounded grid. i.i.d. errors only.

    Returns
    -------
    WeakRobustResult
        Accepts ``.summary()``, ``.to_frame()`` and dict-style lookup.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> z1 = rng.normal(size=n)
    >>> z2 = rng.normal(size=n)
    >>> u = rng.normal(size=n)
    >>> educ = 0.7 * z1 + 0.5 * z2 + 0.5 * u + rng.normal(size=n)
    >>> df = pd.DataFrame({
    ...     "wage": 1.0 + 0.4 * educ + u + rng.normal(size=n),
    ...     "educ": educ, "z1": z1, "z2": z2,
    ... })
    >>> panel = sp.weakrobust(df, y='wage', endog='educ',
    ...                       instruments=['z1', 'z2'],
    ...                       clr_simulations=2000, grid_size=101,
    ...                       random_state=0)
    >>> bool("effective_F" in panel.to_dict())
    True

    Notes
    -----
    **Two conventions.** With one endogenous regressor and none of
    ``cluster`` / ``test_vcov`` / ``subset`` / ``project``, the panel keeps
    the ``ivmodel`` convention
    (``result['convention'] == 'ivmodel'``): AR is an F statistic with
    ``n - k_w - k`` denominator degrees of freedom, CLR / K as R
    ``ivmodel``. Otherwise (``'weakiv'``) every statistic is in Stata
    ``weakiv``'s LM form -- AR ``chi2(k)``, K ``chi2(p)``, J ``chi2(k-p)``,
    the K-J combination (``kwt = 0.8``) and CLR with its conditioning rank
    statistic ``rk_stat`` -- and they reproduce ``weakiv`` to 1e-10 under
    i.i.d., robust and cluster variances. The CLR p-value is the exact
    conditional one: ``weakiv`` approximates it with a 20-node Simpson rule
    for one regressor (differences ~1e-7), and for several simulates it
    with ``AR`` and ``K`` drawn independently although ``AR = K + J``, which
    is a different distribution (p 0.80 where the exact value is 0.75).
    The sets for one regressor invert the reported LM tests exactly; Stata's
    closed-form AR and K intervals invert the Wald form instead, so its own
    AR p-value at its interval endpoint is 0.053, not 0.05.

    References
    ----------
    Anderson–Rubin (1949) Ann. Math. Stat. 20, 46-63.
    Kleibergen (2002) Econometrica 70, 1781-1803.
    Moreira (2003) Econometrica 71, 1027-1048.
    Kleibergen–Paap (2006) J. Econom. 133, 97-126.
    Olea–Pflueger (2013) JBES 31, 358-369.
    Lee–McCrary–Moreira–Porter (2022) AER 112, 3260-3290. [@anderson1949estimation]
    """
    if isinstance(instruments, str):
        instruments = [instruments]
    if exog is not None and isinstance(exog, str):
        exog = [exog]
    endog_list = [endog] if isinstance(endog, str) else [str(e) for e in endog]
    cluster_names = _as_name_list(cluster)
    subset_names = _as_name_list(subset)
    project_names = _as_name_list(project)
    vcov_ef = vcov
    if str(vcov).lower() == "cluster":
        if not cluster_names:
            raise MethodIncompatibility(
                "vcov='cluster' needs cluster=.",
                recovery_hint="Pass cluster='<column>'.",
            )
        if test_vcov is None:
            test_vcov = "cluster"
        vcov_ef = "HC1"  # effective_f_test clusters whenever cluster= is given
    tv = (
        test_vcov
        if test_vcov is not None
        else ("cluster" if cluster_names else "classic")
    )
    if (
        len(endog_list) > 1
        or cluster_names
        or test_vcov is not None
        or subset_names
        or project_names
    ):
        from ._weakiv_multi import weakiv_panel

        out_w = weakiv_panel(
            data,
            y,
            endog_list,
            list(instruments),
            exog,
            h0=h0,
            alpha=alpha,
            test_vcov=tv,
            cluster_names=cluster_names,
            subset=subset_names,
            project=project_names,
        )
        if len(endog_list) == 1:
            ef = effective_f_test(
                data,
                endog_list[0],
                list(instruments),
                exog,
                vcov=vcov_ef,
                cluster=cluster_names or None,
            )
            out_w["first_stage_F"] = ef["first_stage_F"]
            out_w["effective_F"] = ef["F_eff"]
            out_w["strength"] = ef["strength"]
            out_w["tF_critical_value"] = (
                tF_critical_value(ef["F_eff"], alpha=alpha)
                if len(instruments) == 1
                and _tf_level(alpha) is not None
                and np.isfinite(ef["F_eff"])
                else None
            )
        else:
            out_w["first_stage_F"] = out_w["effective_F"] = None
            out_w["tF_critical_value"] = None
            out_w["strength"] = None
        return WeakRobustResult(
            data=out_w,
            endog=endog_list[0] if len(endog_list) == 1 else endog_list,
            instruments=list(instruments),
            n=out_w["n_obs"],
            h0=h0,
            alpha=alpha,
        )
    endog = endog_list[0]
    if np.ndim(h0) > 0:
        h0 = float(np.asarray(h0, dtype=float).reshape(-1)[0])
    h0_val = float(np.asarray(h0, dtype=float).reshape(-1)[0])

    # One estimation sample for every part: the Anderson-Rubin test deleted
    # incomplete rows listwise while the CLR test and the confidence sets
    # failed on them, their errors left in two keys of the result.
    _used = [c for c in [y, endog, *instruments, *(exog or [])] if c in data.columns]
    _complete = data.dropna(subset=_used)
    n_dropped = int(len(data) - len(_complete))
    data = _complete

    ar = anderson_rubin_test(
        data=data,
        y=y,
        endog=endog,
        instruments=instruments,
        exog=exog,
        h0=h0,
        alpha=alpha,
        vcov=vcov,
    )

    out: Dict[str, Any] = {
        "first_stage_F": ar["first_stage_F"],
        "effective_F": ar["effective_F"],
        "beta_2sls": ar["beta_2sls"],
        "ar_stat": ar["ar_stat"],
        "ar_pvalue": ar["ar_pvalue"],
        "ar_ci": ar["ar_ci"],
        "ar_set": ar["ar_set"],
        "tF_critical_value": ar["tF_critical_value"],
        "n_instruments": ar["n_instruments"],
        "strength": ar["strength"],
        "convention": "ivmodel",
        "n_dropped": n_dropped,
    }

    # ── KP rk LM / Wald F (robust rank test) ──────────────────────────
    try:
        from ..iv.weak_identification import kleibergen_paap_rk

        Y, D, Z, W, n_obs = _prep_matrices(
            data,
            y,
            endog,
            instruments,
            exog,
        )
        W_exog = W[:, 1:] if W.shape[1] > 1 else None
        kp = kleibergen_paap_rk(
            endog=D.reshape(-1, 1),
            instruments=Z,
            exog=W_exog,
            add_const=True,
            cov_type="robust",
        )
        out["kp_rk_lm"] = kp.rk_lm
        out["kp_rk_lm_pvalue"] = kp.rk_lm_pvalue
        out["kp_rk_f"] = kp.rk_f
    except Exception as exc:
        out["kp_error"] = str(exc)
        import warnings

        from ..exceptions import StatsPAIWarning

        warnings.warn(
            "the Kleibergen-Paap rk statistics (kp_rk_lm, kp_rk_lm_pvalue, "
            f"kp_rk_f) could not be computed: {exc} (also in 'kp_error'). "
            "The other diagnostics are returned.",
            StatsPAIWarning,
            stacklevel=2,
        )
        n_obs = len(
            data.dropna(subset=[y, endog] + list(instruments) + list(exog or []))
        )

    # ── CLR statistic + p-value at H0 ─────────────────────────────────
    if include_clr:
        try:
            from ..iv.weak_identification import conditional_lr_test

            clr_res = conditional_lr_test(
                y=y,
                endog=endog,
                instruments=list(instruments),
                exog=list(exog) if exog else None,
                data=data,
                beta0=h0_val,
                n_simulations=clr_simulations,
                random_state=random_state,
                method=clr_method,
            )
            out["clr_stat"] = clr_res.statistic
            out["clr_pvalue"] = clr_res.pvalue
        except Exception as exc:  # pragma: no cover
            out["clr_error"] = str(exc)
            _warn_part_failed("the CLR test (clr_stat, clr_pvalue)", "clr_error", exc)

    # ── CLR + K confidence sets via grid inversion ────────────────────
    if include_clr or include_k:
        try:
            from ..iv.weak_iv_ci import conditional_lr_ci, k_test_ci

            level = 1.0 - alpha
            exog_arg = list(exog) if exog else None
            if include_clr:
                clr_cs = conditional_lr_ci(
                    y=y,
                    endog=endog,
                    instruments=list(instruments),
                    exog=exog_arg,
                    data=data,
                    level=level,
                    n_grid=grid_size,
                    n_sim=max(clr_simulations // 4, 2000),
                    random_state=random_state,
                    method=clr_method,
                )
                lo, hi = float(clr_cs.lower), float(clr_cs.upper)
                out["clr_ci"] = (lo, hi)
                out["clr_set"] = clr_cs.as_intervals()
                out["clr_is_empty"] = bool(clr_cs.is_empty)
                out["clr_is_unbounded"] = bool(clr_cs.is_unbounded)
            if include_k:
                k_cs = k_test_ci(
                    y=y,
                    endog=endog,
                    instruments=list(instruments),
                    exog=exog_arg,
                    data=data,
                    level=level,
                    n_grid=grid_size,
                )
                # the hull; ``k_set`` lists the pieces (the K statistic is
                # zero at the AR maximiser too, so there are often two)
                out["k_ci"] = (float(k_cs.lower), float(k_cs.upper))
                out["k_set"] = k_cs.as_intervals()
                out["k_is_empty"] = bool(k_cs.is_empty)
                out["k_is_unbounded"] = bool(k_cs.is_unbounded)
                # K stat and p at h0 itself. Through 1.28.0 these were read
                # off the grid point nearest h0 -- the grid is centred on the
                # 2SLS estimate, so the reported "K at h0" was K at a
                # different beta (0.8% off on the docstring example, and the
                # grid endpoint whenever h0 lay outside the grid).
                k_at_h0 = k_test_ci(
                    y=y,
                    endog=endog,
                    instruments=list(instruments),
                    exog=exog_arg,
                    data=data,
                    level=level,
                    beta_grid=np.array([h0_val]),
                )
                _k_stat = float(k_at_h0.statistic[0])
                out["k_stat"] = _k_stat
                out["k_pvalue"] = float(stats.chi2.sf(_k_stat, df=1))
        except Exception as exc:  # pragma: no cover
            out["weak_iv_ci_error"] = str(exc)
            _warn_part_failed("the CLR / K confidence sets", "weak_iv_ci_error", exc)

    return WeakRobustResult(
        data=out,
        endog=endog,
        instruments=list(instruments),
        n=int(n_obs),
        h0=h0,
        alpha=alpha,
    )


__all__ = [
    "effective_f_test",
    "tF_critical_value",
    "anderson_rubin_test",
    "weakrobust",
    "WeakRobustResult",
]
