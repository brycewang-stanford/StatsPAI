"""
Bias-corrected least-squares dummy-variable estimator for dynamic panels.

The within (LSDV / fixed-effects) estimator of a dynamic panel is
inconsistent for fixed ``T``: demeaning correlates ``y_{i,t-1}`` with the
demeaned error, producing the Nickell (1981) bias of order ``1/T`` that does
not vanish as ``N -> infinity``. GMM removes it by instrumenting. The
*other* route, due to Kiviet (1995) and extended by Bun & Kiviet (2003) and
Bruno (2005), is to estimate the bias analytically and subtract it:

    beta_LSDVC = beta_LSDV - Bias_hat(gamma_tilde, sigma2_tilde)

where the bias approximation is evaluated at a consistent preliminary
estimate. Monte-Carlo evidence (Judson & Owen 1999; Bruno 2005) is that
LSDVC has markedly smaller RMSE than the GMM estimators in the small-``N``,
small-``T`` panels common in macro applications, precisely where GMM's
many-instrument problems bite hardest.

The trade-off is that it buys that efficiency with a stronger maintained
model: the correction is derived for strictly exogenous regressors and
homoskedastic errors, and its standard errors have to be bootstrapped
because the analytic ones do not account for the estimated correction.

References
----------
Kiviet, J.F. (1995).
"On Bias, Inconsistency, and Efficiency of Various Estimators in Dynamic
Panel Data Models." *Journal of Econometrics*, 68(1), 53-78.
[@kiviet1995bias]

Bun, M.J.G. and Kiviet, J.F. (2003).
"On the Diminishing Returns of Higher-Order Terms in Asymptotic Expansions
of Bias." *Economics Letters*, 79(2), 145-152. [@bun2003diminishing]

Bruno, G.S.F. (2005).
"Approximating the Bias of the LSDV Estimator for Dynamic Unbalanced Panel
Data Models." *Economics Letters*, 87(3), 361-366. [@bruno2005approximating]

Nickell, S. (1981). *Econometrica*, 49(6), 1417-1426. [@nickell1981biases]
"""

from __future__ import annotations

import warnings
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from ..core._collinear import independent_columns
from ..core._linalg import lstsq as _lstsq
from ..core.results import CausalResult
from ..exceptions import IdentificationFailure
from ._dynpanel._data import build_panel_arrays
from ._dynpanel._spec import parse_terms, term_name

__all__ = ["xtlsdvc"]

_INITIAL_CHOICES = ("ab", "ah", "bb")


def _within_ols(y: np.ndarray, X: np.ndarray, unit: np.ndarray) -> Any:
    """Fixed-effects (within) OLS. Returns ``(beta, resid, dof)``."""
    yd = y.copy()
    Xd = X.copy()
    for u in np.unique(unit):
        rows = unit == u
        yd[rows] -= yd[rows].mean()
        Xd[rows] -= Xd[rows].mean(axis=0)
    beta, *_ = _lstsq(Xd, yd, rcond=None)
    resid = yd - Xd @ beta
    dof = y.size - np.unique(unit).size - X.shape[1]
    return beta, resid, max(dof, 1), Xd


def xtlsdvc(
    data: pd.DataFrame,
    y: str,
    x: Optional[Sequence[str]] = None,
    id: str = "id",
    time: str = "time",
    initial: str = "ab",
    bias_order: int = 2,
    alpha: float = 0.05,
    bootstrap: int = 0,
    seed: Optional[int] = None,
    *,
    plug_in: str = "bruno",
) -> CausalResult:
    """
    Bias-corrected LSDV (LSDVC) estimator for dynamic panels.

    Equivalent to Stata's ``xtlsdvc`` (Bruno 2005).

    Parameters
    ----------
    data : pd.DataFrame
        Panel in long format.
    y : str
        Dependent variable. Its first lag is added automatically — do **not**
        pass a hand-built lag in ``x``.
    x : list of str, optional
        Strictly exogenous regressors. Accepts the same lag-operator syntax
        as :func:`~statspai.gmm.arellano_bond.xtabond` (``"l(0/1).w"``).
    id, time : str
        Unit and period identifiers.
    initial : {'ab', 'ah', 'bb'}, default 'ab'
        Consistent estimator used to evaluate the bias expression:
        Arellano-Bond, Anderson-Hsiao, or Blundell-Bond system GMM. The
        correction is only as good as this input, and the three can disagree
        materially on a persistent series — ``'bb'`` is the safer choice
        there, for the same reason system GMM is.
    bias_order : {1, 2, 3}, default 2
        How many terms of the Bun-Kiviet expansion to subtract: ``O(1/T)``,
        ``O(1/NT)``, or ``O(1/NT^2)``. Bun & Kiviet (2003) find diminishing
        returns beyond the second.
    alpha : float, default 0.05
        Significance level.
    bootstrap : int, default 0
        Number of parametric-bootstrap replications for the standard errors.
        **The reported analytic standard errors are the LSDV ones and do not
        account for the bias correction**, exactly as in Stata's
        ``xtlsdvc``; set this to get honest ones. 0 skips the bootstrap and
        warns.
    seed : int, optional
        Seed for the bootstrap.
    plug_in : {'bruno', 'consistent'}, default 'bruno'
        How the deterministic part of the lagged outcome enters the bias
        expression. ``'bruno'`` is Stata's ``xtlsdvc``: the within-demeaned
        residuals of the preliminary fit stand in for the errors, so the
        deterministic part keeps each unit's mean error and the correction
        is too small by a share that does not vanish as ``N`` grows (7% of
        the Nickell bias at ``T = 7``, ``rho = 0.5``; see Notes).
        ``'consistent'`` removes the expected contribution of that mean
        error, ``sigma^2 / T_i`` times a known quadratic form, and the
        first-order term is then the exact inconsistency of LSDV.

    Returns
    -------
    CausalResult
        ``estimate`` / ``se`` are the corrected lagged-Y coefficient.
        ``detail`` holds the full corrected table, the uncorrected LSDV
        coefficients, and the subtracted bias.

    Notes
    -----
    The bias expression is the Bun-Kiviet/Bruno one, evaluated per unit on
    the balanced period grid with a selection matrix marking the observed
    rows (so unbalanced panels are handled as in Bruno 2005). Validated
    against Stata's ``xtlsdvc`` at all three bias orders and all three
    initial estimators.

    **The plug-in.** The first-order term is ``sigma^2 tr(P) q_1`` with
    ``Q = [E(W)' M E(W) + sigma^2 tr(P'P) e_1 e_1']^{-1}``, where ``E(W)``
    holds the deterministic part of the lagged outcome, ``y_{-1} - C e``.
    The errors ``e`` are not observed. Stata uses the within-demeaned
    residuals ``M u`` of the preliminary fit, which equal ``e - ebar_i``, so
    the feasible deterministic part is ``E(y_{-1}) + ebar_i C iota`` and
    ``E(W)' M E(W)`` is too large by ``(sigma^2 / T_i) iota' C' M C iota``
    per unit in expectation. The correction is therefore too small. With
    no regressors, ``rho = 0.5`` and seven usable periods the exact
    inconsistency of LSDV is -0.2353 and the ``'bruno'`` first-order term
    converges to -0.2195, leaving a bias of -0.016 at any ``N``;
    ``plug_in='consistent'`` subtracts the expected excess and converges to
    -0.2353. The default stays ``'bruno'`` because it reproduces Stata.

    **When to prefer this over GMM.** Small ``N`` with small ``T`` — the
    regime where the GMM instrument count rivals the number of units and
    the Hansen test stops being informative. LSDVC uses no instruments at
    all, so it cannot be undone by instrument proliferation; the price is
    that it assumes strict exogeneity and homoskedasticity, which GMM does
    not.

    Examples
    --------
    >>> import statspai as sp
    >>> res = sp.xtlsdvc(df, y='n', x=['w', 'k'], id='id',   # doctest: +SKIP
    ...                  time='year', initial='bb', bootstrap=200)

    References
    ----------
    Kiviet, J.F. (1995). *Journal of Econometrics* 68(1), 53-78.
    [@kiviet1995bias]
    Bruno, G.S.F. (2005). *Economics Letters* 87(3), 361-366.
    [@bruno2005approximating]
    """
    if initial not in _INITIAL_CHOICES:
        raise ValueError(
            f"initial must be one of {_INITIAL_CHOICES} "
            f"(Arellano-Bond, Anderson-Hsiao, Blundell-Bond), got {initial!r}."
        )
    if plug_in not in ("bruno", "consistent"):
        raise ValueError(
            "plug_in must be 'bruno' (Stata's xtlsdvc) or 'consistent', "
            f"got {plug_in!r}."
        )
    if bias_order not in (1, 2, 3):
        raise ValueError(
            "bias_order must be 1 (O(1/T)), 2 (O(1/NT)) or 3 (O(1/NT^2)), "
            f"got {bias_order!r}."
        )

    x_terms = parse_terms(x)
    base_vars = list(dict.fromkeys([t.var for t in x_terms]))
    panel = build_panel_arrays(data, id, time, [y] + base_vars)
    n_periods = panel.n_periods
    if n_periods < 3:
        raise ValueError(
            f"LSDVC needs at least 3 periods to form a lag and a within "
            f"transform; got {n_periods}."
        )

    Y = panel.get(y)
    Ly = np.full_like(Y, np.nan)
    Ly[:, 1:] = Y[:, :-1]
    X_grids = []
    for term in x_terms:
        arr = panel.get(term.var)
        shifted = np.full_like(arr, np.nan)
        if term.lag == 0:
            shifted = arr
        elif term.lag < n_periods:
            shifted[:, term.lag :] = arr[:, : n_periods - term.lag]
        X_grids.append(shifted)

    # --- consistent preliminary estimate -----------------------------------
    from ._dynpanel import fit_dynamic_panel

    method = {"ab": "difference", "ah": "ah", "bb": "system"}[initial]
    with warnings.catch_warnings():
        # The preliminary fit's own diagnostics are not the subject here; the
        # correction only needs its point estimate.
        warnings.simplefilter("ignore")
        prelim = fit_dynamic_panel(
            data,
            y=y,
            x=list(x or []),
            id=id,
            time=time,
            lags=1,
            method=method,
            constant=False,
        )
    prelim_names = list(prelim["names"])
    gamma = float(prelim["beta"][0])
    beta_x = np.asarray(prelim["beta"][1:], dtype=float)

    # --- residuals from the preliminary fit, on the full grid ---------------
    resid_grid = Y - gamma * Ly
    for j, grid in enumerate(X_grids):
        resid_grid = resid_grid - beta_x[j] * grid
    usable = np.isfinite(resid_grid)

    # --- LSDV (within) regression on the usable sample ----------------------
    ui, ti = np.nonzero(usable)
    if ui.size <= len(x_terms) + 2:
        raise ValueError("not enough usable observations for the LSDV regression.")
    design = np.column_stack([Ly[ui, ti]] + [g[ui, ti] for g in X_grids])
    within = design - pd.DataFrame(design).groupby(ui).transform("mean").to_numpy()
    labels = [f"L.{y}"] + [term_name(t) for t in x_terms]
    dependent = independent_columns(within, labels)[1]
    if dependent:
        raise IdentificationFailure(
            f"sp.xtlsdvc: {[o['variable'] for o in dependent]} collinear with the "
            "other regressors within units, so the coefficients are not identified.",
            recovery_hint="Drop the redundant regressor.",
            diagnostics={"omitted": dependent},
        )
    b_lsdv, within_resid, dof, Xd = _within_ols(Y[ui, ti], design, ui)
    k = design.shape[1]

    # --- Bun-Kiviet / Bruno bias approximation ------------------------------
    # Everything below lives on the balanced grid with the first period
    # dropped (it has no lag), with unobserved cells zeroed and marked by the
    # selection matrix S_i -- the construction in Bruno (2005).
    T = n_periods - 1
    sel = usable[:, 1:].astype(float)
    keep_units = sel.sum(axis=1) > 0
    sel = sel[keep_units]
    n_used = int(keep_units.sum())

    ones = np.ones((T, 1))
    eye = np.eye(T)
    Lmat = np.eye(T, k=-1)
    C = Lmat @ np.linalg.inv(eye - gamma * Lmat)

    def _grid(arr: Any) -> Any:
        out = np.nan_to_num(arr[:, 1:], nan=0.0)[keep_units]
        return out * sel

    ly = _grid(Ly)
    eps = _grid(resid_grid)
    xs = [_grid(g) for g in X_grids]

    e1 = np.zeros((k, 1))
    e1[0, 0] = 1.0
    WMW = np.zeros((k, k))
    WPMW = np.zeros((k, k))
    WPPW = np.zeros((k, k))
    uMu = 0.0
    mean_error_excess = 0.0  # sum_i (1 / T_i) iota' S C' M C S iota
    tr = dict(P=0.0, PP=0.0, PtP=0.0, PtPP=0.0, PtPPtP=0.0)
    dof_sum = 0.0

    for i in range(n_used):
        S = np.diag(sel[i])
        Ti = float(sel[i].sum())
        if Ti <= 0:
            continue
        dof_sum += Ti - 1.0
        M = S @ (eye - ones @ ones.T / Ti) @ S
        ei = eps[i][:, None]
        lybar = ly[i][:, None] - C @ M @ ei
        Wi = np.column_stack([lybar] + [g[i][:, None] for g in xs])
        P = M @ C
        PtP = P.T @ P
        tr["P"] += np.trace(P)
        tr["PP"] += np.trace(P @ P)
        tr["PtP"] += np.trace(PtP)
        tr["PtPP"] += np.trace(PtP @ P)
        tr["PtPPtP"] += np.trace(PtP @ PtP)
        WMW += Wi.T @ M @ Wi
        WPMW += Wi.T @ (P @ M) @ Wi
        WPPW += Wi.T @ (P @ P.T) @ Wi
        uMu += float((ei.T @ M @ ei).item())
        c_iota = C @ sel[i][:, None]
        mean_error_excess += float((c_iota.T @ M @ c_iota).item()) / Ti

    sigma2 = uMu / max(dof_sum - k, 1.0)
    if plug_in == "consistent":
        # The demeaned residuals leave ebar_i C iota in the deterministic part
        # of the lagged outcome; its expected square is removed here.
        WMW[0, 0] -= sigma2 * mean_error_excess
    Q = np.linalg.inv(WMW + sigma2 * tr["PtP"] * (e1 @ e1.T))
    q11 = float((e1.T @ Q @ e1).item())
    Qe1 = Q @ e1

    bias = sigma2 * tr["P"] * Qe1
    if bias_order >= 2:
        QWPMW = Q @ WPMW
        bias = bias - sigma2 * (
            (
                QWPMW
                + np.trace(QWPMW) * np.eye(k)
                + 2 * sigma2 * q11 * tr["PtPP"] * np.eye(k)
            )
            @ Qe1
        )
    if bias_order >= 3:
        QWPPW = Q @ WPPW
        bias = bias + (sigma2**2) * tr["P"] * (
            2 * q11 * (QWPPW @ Qe1)
            + (
                float((e1.T @ Q.T @ WPPW @ Qe1).item())
                + q11 * np.trace(QWPPW)
                + 2 * tr["PtPPtP"] * q11**2
            )
            * Qe1
        )
    bias = np.asarray(bias).ravel()
    b_corrected = np.asarray(b_lsdv).ravel() - bias

    # --- standard errors -----------------------------------------------------
    XtX_inv = np.linalg.inv(Xd.T @ Xd)
    s2 = float(within_resid @ within_resid) / dof
    se = np.sqrt(np.maximum(np.diag(s2 * XtX_inv), 0.0))
    se_source = "LSDV (analytic; does not reflect the bias correction)"

    boot_failed = 0
    if bootstrap and bootstrap > 0:
        # Unit effects at the corrected coefficients: the mean residual of
        # each unit over the rows the estimation used.
        fitted_resid = Y - b_corrected[0] * Ly
        for j, grid in enumerate(X_grids):
            fitted_resid = fitted_resid - b_corrected[1 + j] * grid
        fitted_resid = np.where(usable, fitted_resid, np.nan)
        counts = usable.sum(axis=1)
        eta = np.where(
            counts > 0,
            np.nansum(fitted_resid, axis=1) / np.maximum(counts, 1),
            0.0,
        )
        se, boot_failed = _bootstrap_se(
            data,
            y,
            list(x or []),
            id,
            time,
            initial,
            bias_order,
            b_corrected,
            s2,
            bootstrap,
            seed,
            panel=panel,
            Y=Y,
            X_grids=X_grids,
            usable=usable,
            eta=eta,
            plug_in=plug_in,
        )
        se_source = f"parametric bootstrap ({bootstrap} replications)"
    else:
        warnings.warn(
            "LSDVC standard errors are the *uncorrected* LSDV ones: the "
            "analytic formula does not account for the estimated bias "
            "correction, so they understate the true uncertainty. Stata's "
            "xtlsdvc has the same caveat and also requires a bootstrap. Pass "
            "bootstrap=200 (or more) for honest inference.",
            stacklevel=2,
        )

    names = [f"L1.{y}"] + [term_name(t) for t in x_terms]
    z = np.where(se > 0, b_corrected / se, np.nan)
    detail = pd.DataFrame(
        {
            "variable": names,
            "coefficient": b_corrected,
            "se": se,
            "z": z,
            "pvalue": 2 * stats.norm.sf(np.abs(z)),
            "ci_lower": b_corrected - stats.norm.ppf(1 - alpha / 2) * se,
            "ci_upper": b_corrected + stats.norm.ppf(1 - alpha / 2) * se,
            "lsdv_uncorrected": np.asarray(b_lsdv).ravel(),
            "bias_subtracted": bias,
        }
    )
    z_crit = stats.norm.ppf(1 - alpha / 2)
    rho, rho_se = float(b_corrected[0]), float(se[0])

    return CausalResult(
        method=f"Bias-corrected LSDV (LSDVC, initial={initial}, order {bias_order})",
        estimand="rho (AR coefficient)",
        estimate=rho,
        se=rho_se,
        pvalue=float(2 * stats.norm.sf(abs(rho / rho_se))) if rho_se > 0 else np.nan,
        ci=(rho - z_crit * rho_se, rho + z_crit * rho_se),
        alpha=alpha,
        n_obs=int(ui.size),
        detail=detail,
        model_info={
            "method": "LSDVC",
            "initial": initial,
            "initial_names": prelim_names,
            "bias_order": bias_order,
            "plug_in": plug_in,
            "initial_rho": gamma,
            "n_units": n_used,
            "n_obs": int(ui.size),
            "n_periods": int(T),
            "sigma2": sigma2,
            "se_source": se_source,
            "bootstrap": int(bootstrap),
            "bootstrap_failed": int(boot_failed),
        },
        _citation_key="lsdvc",
    )


def _bootstrap_se(
    data: Any,
    y: Any,
    x: Any,
    id: Any,
    time: Any,
    initial: Any,
    bias_order: Any,
    beta: Any,
    s2: Any,
    reps: Any,
    seed: Any,
    *,
    panel: Any,
    Y: np.ndarray,
    X_grids: List[np.ndarray],
    usable: np.ndarray,
    eta: np.ndarray,
    plug_in: str = "bruno",
) -> Tuple[np.ndarray, int]:
    """Parametric bootstrap over the fitted dynamic process.

    Draws normal errors with the LSDV residual variance and regenerates
    ``y_it = rho y_i,t-1 + x_it'b + eta_i + e_it`` from the corrected
    coefficients, holding the regressors and the estimated unit effects
    ``eta_i`` fixed, on the periods the estimation used (``usable``). Other
    observed values of ``y`` -- each unit's first period, and the period
    after a gap, which has no lag -- are kept as initial conditions, and a
    missing ``y`` stays missing. The whole LSDVC pipeline is then re-run.
    This is the only honest way to price the correction: the analytic LSDV
    variance treats the subtracted bias as known.

    Until 1.40.2 the regeneration was ``y_t = rho y_{t-1} + e_t`` over
    consecutive rows: no regressors, no unit effects, across gaps, and it
    filled in missing outcomes.

    Returns the standard errors and the number of replications that failed.
    """
    rng = np.random.default_rng(seed)
    sigma = np.sqrt(max(s2, 0.0))
    rho = float(beta[0])
    mean_part = np.zeros_like(Y)
    for j, grid in enumerate(X_grids):
        mean_part = mean_part + float(beta[1 + j]) * np.nan_to_num(grid, nan=0.0)
    mean_part = mean_part + eta[:, None]

    ui = pd.Index(panel.units).get_indexer(data[id])
    ti = pd.Index(panel.times).get_indexer(data[time])
    placed = (ui >= 0) & (ti >= 0)
    rows = np.flatnonzero(placed)
    y_values = pd.to_numeric(data[y], errors="coerce").to_numpy(dtype=float)

    draws: List[np.ndarray] = []
    failed = 0
    for _ in range(int(reps)):
        noise = rng.normal(scale=sigma, size=Y.shape)
        Yb = Y.copy()
        for t in range(1, Y.shape[1]):
            cells = usable[:, t]
            Yb[cells, t] = (
                rho * Yb[cells, t - 1] + mean_part[cells, t] + noise[cells, t]
            )
        values = y_values.copy()
        values[rows] = Yb[ui[rows], ti[rows]]
        boot = data.copy()
        boot[y] = values
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = xtlsdvc(
                    boot,
                    y=y,
                    x=x,
                    id=id,
                    time=time,
                    initial=initial,
                    bias_order=bias_order,
                    bootstrap=0,
                    plug_in=plug_in,
                )
            draws.append(fit.detail["coefficient"].to_numpy(float))
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            # a degenerate replication; counted and reported, not hidden
            failed += 1

    if failed:
        warnings.warn(
            f"The LSDVC bootstrap could not refit {failed} of {int(reps)} "
            "replications; the standard errors use the other "
            f"{int(reps) - failed}.",
            stacklevel=3,
        )
    if len(draws) < 2:
        warnings.warn(
            "The LSDVC bootstrap produced fewer than two usable replications; "
            "the standard errors are reported as missing.",
            stacklevel=3,
        )
        return np.full(len(beta), np.nan), failed
    _ret: np.ndarray = np.asarray(draws).std(axis=0, ddof=1)
    return _ret, failed


CausalResult._CITATIONS["lsdvc"] = (
    "@article{bruno2005approximating,\n"
    "  title={Approximating the Bias of the LSDV Estimator for Dynamic "
    "Unbalanced Panel Data Models},\n"
    "  author={Bruno, Giovanni S. F.},\n"
    "  journal={Economics Letters},\n"
    "  volume={87},\n"
    "  number={3},\n"
    "  pages={361--366},\n"
    "  year={2005},\n"
    "  publisher={Elsevier}\n"
    "}"
)
