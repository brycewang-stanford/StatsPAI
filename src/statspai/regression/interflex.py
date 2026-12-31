"""
Multiplicative interaction models with diagnostics (interflex).

Native port of the estimation core of Hainmueller, Mummolo and Xu's
**interflex** (R and Stata): the conditional marginal effect of a
treatment ``D`` on ``Y`` across a moderator ``X``, estimated three ways.

- ``estimator="linear"``: the conventional ``Y ~ X + D + D*X (+ Z)``
  model; ``ME(x) = b_D + b_DX * x`` with delta-method standard errors
  from a heteroskedasticity-robust (HC1) covariance, plus the average
  treatment / marginal effect over the sample.
- ``estimator="binning"``: the moderator is cut into ``nbins`` bins at
  its sample quantiles and a fully interacted model is fitted with one
  intercept, slope, treatment effect and treatment-by-moderator slope
  per bin (each centred at the bin median), so the treatment effect at
  each bin median is a single coefficient. The Wald and likelihood-ratio
  tests of the linear-interaction restriction against this model and the
  L-kurtosis of ``X`` are the diagnostics of the paper.
- ``estimator="kernel"``: a local linear regression of ``Y`` on
  ``D`` and ``X - x`` at every evaluation point ``x`` with Gaussian
  kernel weights ``phi((X - x)/h(x))``, where ``h(x)`` adapts the
  bandwidth to the moderator's density exactly as ``interflex`` does
  (``h(x) = bw * sqrt(geometric mean density / density(x))``, with the
  Gaussian kernel density of :mod:`statspai.core._binned_kde`, which
  agrees with R's ``density()`` as a black box).

Every convention -- R's type-7 quantiles and right-closed ``cut`` for
the bins, the bin medians as centring points, HC1 covariances, the
linear-binning density estimate, the adaptive bandwidth, the
zero-weight guard -- follows the R package so that Track A module 87
can compare the two implementations on identical bytes.

References
----------
[@hainmueller2019much] Hainmueller, Mummolo and Xu (2019), *Political
Analysis* 27(2), 163--192.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import check_columns, require_choice, weight_rule
from ..core._binned_kde import binned_gaussian_kde
from ..core._call_record import records_call
from ..core._joint_wald import wald_or_drop
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import pinv as _pinv
from ..core.results import CausalResult
from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = ["interflex", "interflex_plot"]


# ----------------------------------------------------------------------
# Ports of the R primitives interflex relies on
# ----------------------------------------------------------------------


def r_density(
    x: np.ndarray,
    n_user: int = 512,
    cut: float = 3.0,
    bw: Optional[float] = None,
    weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Gaussian kernel density of ``x`` on ``n_user`` equispaced points.

    Silverman's rule-of-thumb bandwidth (unless ``bw`` is given) and the
    linearly binned estimator of :mod:`statspai.core._binned_kde`, read on
    ``[min(x) - cut*bw, max(x) + cut*bw]``. This is the density that R
    ``interflex`` uses for its adaptive bandwidth (R's default ``density()``
    call); the agreement with R is checked as a black box in
    ``tests/reference_parity/test_binned_kde_blackbox.py``. ``weights`` are the
    observation weights of the fit: they are scaled to sum to one and enter
    the density but not its bandwidth, as in ``interflex(weights = )``.

    Returns
    -------
    (points, density, bw)
    """
    mass = None
    if weights is not None:
        mass = np.asarray(weights, dtype=float)
        mass = mass / mass.sum()
    return binned_gaussian_kde(
        np.asarray(x, dtype=float), weights=mass, bw=bw, n=n_user, cut=cut
    )


def l_kurtosis(x: np.ndarray) -> float:
    """Sample L-kurtosis ``tau_4 = l_4 / l_2`` (Hosking's unbiased estimators)."""
    xs = np.sort(np.asarray(x, dtype=float))
    n = xs.size
    i = np.arange(1, n + 1, dtype=float)
    b0 = xs.mean()
    b1 = np.sum((i - 1) / (n - 1) * xs) / n
    b2 = np.sum((i - 1) * (i - 2) / ((n - 1) * (n - 2)) * xs) / n
    b3 = np.sum((i - 1) * (i - 2) * (i - 3) / ((n - 1) * (n - 2) * (n - 3)) * xs) / n
    l2 = 2 * b1 - b0
    l4 = 20 * b3 - 30 * b2 + 12 * b1 - b0
    return float(l4 / l2)


def _r_cut_groups(x: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    """R ``cut(x, breaks, labels = FALSE)`` (right-closed) with the minimum
    assigned to the first bin, as interflex does."""
    g = np.searchsorted(cuts, x, side="left")  # cuts[g-1] < x <= cuts[g]
    g = np.clip(g, 1, len(cuts) - 1)
    g[x == x.min()] = 1
    return g


def _ols(X: np.ndarray, y: np.ndarray, w: Optional[np.ndarray], cov_type: str):
    """(W)LS with HC1 or homoscedastic covariance (R ``lm`` + ``sandwich``).

    A row of weight zero is not an observation of the regression: it is not in
    the residual degrees of freedom (``lm``) nor in the HC1 factor (``fixest``).
    R ``sandwich`` counts it in one of its two ``n`` and not in the other, so
    its standard errors shrink by the share of such rows; that is not repeated.
    """
    n, k = X.shape
    if w is not None:
        n = int(np.count_nonzero(w))
    if w is None:
        XtX = X.T @ X
        beta, *_ = _lstsq(X, y, rcond=None)
        resid = y - X @ beta
        bread = _pinv(XtX)
        if cov_type == "robust":
            meat = (X * (resid**2)[:, None]).T @ X
            V = bread @ meat @ bread * (n / (n - k))
        else:
            sigma2 = float(resid @ resid) / (n - k)
            V = bread * sigma2
    else:
        sw = np.sqrt(w)
        Xw = X * sw[:, None]
        yw = y * sw
        beta, *_ = _lstsq(Xw, yw, rcond=None)
        resid = y - X @ beta
        bread = _pinv(Xw.T @ Xw)
        if cov_type == "robust":
            # sandwich on a weighted lm: scores w_i e_i x_i.
            meat = (X * ((w * resid) ** 2)[:, None]).T @ X
            V = bread @ meat @ bread * (n / (n - k))
        else:
            sigma2 = float(np.sum(w * resid**2)) / (n - k)
            V = bread * sigma2
    return beta, V, resid


def _gaussian_loglik(resid: np.ndarray, w: Optional[np.ndarray]) -> float:
    """``logLik.lm`` for an unweighted / weighted least-squares fit."""
    if w is not None:
        resid, w = resid[w > 0], w[w > 0]
    n = resid.size
    if w is None:
        rss = float(resid @ resid)
        return float(-0.5 * n * (np.log(2 * np.pi) + 1 - np.log(n) + np.log(rss)))
    rss = float(np.sum(w * resid**2))
    return float(
        0.5 * np.sum(np.log(w))
        - 0.5 * n * (np.log(2 * np.pi) + 1 - np.log(n) + np.log(rss))
    )


# ----------------------------------------------------------------------
# Bandwidth cross-validation (port of interflex.kernel's CV block)
# ----------------------------------------------------------------------


def _create_folds(labels: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Port of ``interflex:::createFolds(factor(D), k, list = FALSE)``:
    within each level of ``labels``, ``n_level %/% k`` full copies of
    ``1..k`` plus ``n_level %% k`` spare fold ids drawn at random, all
    shuffled; a level with fewer than ``k`` members gets ``n_level``
    distinct fold ids. Returns 0-based fold ids."""
    n = len(labels)
    fold = np.zeros(n, dtype=int)
    if k >= n:
        return np.arange(n)
    for lev in np.unique(labels):
        pos = np.where(labels == lev)[0]
        m = len(pos)
        reps, spares = divmod(m, k)
        if reps > 0:
            seq = np.tile(np.arange(k), reps)
            if spares > 0:
                seq = np.concatenate([seq, rng.choice(k, size=spares, replace=False)])
            fold[pos] = rng.permutation(seq)
        else:
            fold[pos] = rng.choice(k, size=m, replace=False)
    return fold


def _kernel_cv(
    Y: np.ndarray,
    D: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    W: np.ndarray,
    x_eval: np.ndarray,
    bw_grid: Union[int, Sequence[float]],
    kfold: int,
    metric: str,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """The cross-validation of ``interflex:::interflex.kernel`` (``bw = NULL``):

    - grid: ``exp(seq(log(range/100), log(range), length.out = grid))``;
    - folds: ``createFolds(factor(D))`` over observations;
    - per fold and bandwidth: local-linear WLS on the training sample at
      every point of the *full-sample* evaluation grid ``x_eval`` (as the
      R code does), adaptive bandwidth from the training sample's
      ``density()``; the coefficient vector (including the grid point
      ``x0``) is interpolated to each test observation between its two
      nearest grid points (``esCoef.cv``), the linear predictor is
      formed, and the MSE / MAE of ``y`` is recorded; folds with fewer
      than three usable test observations or fewer than ``neval / 2``
      converged grid fits score ``NA``, later replaced by the worst fold;
    - selection: ``which.min(MSE / Num.Eff.Points)`` over the grid.
    """
    if isinstance(bw_grid, (int, np.integer)):
        n_grid = int(bw_grid)
        if n_grid < 2:
            raise ValueError("bw_grid must have at least two candidates")
        rng_x = float(X.max() - X.min())
        grid = np.exp(np.linspace(np.log(rng_x / 100.0), np.log(rng_x), n_grid))
    else:
        grid = np.asarray(list(bw_grid), dtype=float)
        if grid.size == 0 or np.any(grid <= 0):
            raise ValueError("bw_grid must be positive bandwidths")
    if int(kfold) < 2:
        raise ValueError("kfold must be >= 2")
    # factor(D): every distinct value of D is a stratum (two for a 0/1 D).
    fold = _create_folds(D, int(kfold), rng)
    neval = len(x_eval)
    pz = Z.shape[1]

    def _fold_error(bw: float, train: np.ndarray, test: np.ndarray):
        Xt, Yt, Dt, Zt, Wt = X[train], Y[train], D[train], Z[train], W[train]
        xd, yd, _ = r_density(Xt, weights=Wt)
        dens_mean = float(np.exp(np.mean(np.log(yd[yd > 0]))))
        rows = []
        for x0 in x_eval:
            delta = Xt - x0
            temp = yd[int(np.argmin(np.abs(xd - x0)))]
            bw_use = bw * np.sqrt(dens_mean / temp)
            w = stats.norm.pdf(delta / bw_use) * Wt
            if np.any(w == 0):
                nz = w[w != 0]
                if nz.size == 0:
                    continue
                w = w + nz.min()
            if w.max() == 0:
                continue
            Xl = np.column_stack([np.ones(len(Yt)), delta, Dt, Dt * delta, Zt])
            sw = np.sqrt(w)
            beta, *_ = _lstsq(Xl * sw[:, None], Yt * sw, rcond=None)
            if not np.all(np.isfinite(beta)):
                continue
            rows.append(np.concatenate([[x0], beta]))
        n_eff = len(rows)
        if n_eff <= neval / 2:
            return np.nan, np.nan, np.nan
        coef = np.asarray(rows)
        xg = coef[:, 0]
        inside = (X[test] >= Xt.min()) & (X[test] <= Xt.max())
        tidx = test[inside]
        if len(tidx) < 3:
            return np.nan, np.nan, np.nan
        preds = np.empty(len(tidx))
        for i, ii in enumerate(tidx):
            xi = X[ii]
            dist = np.abs(xg - xi)
            l1 = int(np.argmin(dist))
            d1 = dist[l1]
            dist2 = dist.copy()
            dist2[l1] = np.inf
            l2 = int(np.argmin(dist2))
            d2 = dist2[l2]
            if d1 == 0:
                c = coef[l1]
            elif d2 == 0:
                c = coef[l2]
            else:
                c = (coef[l1] * d2 + coef[l2] * d1) / (d1 + d2)
            x0i = c[0]
            b0, bdx, bD, bDdx = c[1], c[2], c[3], c[4]
            link = b0 + bD * D[ii] + bDdx * (xi - x0i) * D[ii] + bdx * (xi - x0i)
            if pz:
                link += float(Z[ii] @ c[5 : 5 + pz])
            preds[i] = link
        true = Y[tidx]
        if len(np.unique(true)) <= 1 or len(preds) < 3:
            return np.nan, np.nan, np.nan
        return (
            n_eff,
            float(np.mean((true - preds) ** 2)),
            float(np.mean(np.abs(true - preds))),
        )

    err = np.full((len(grid), int(kfold), 3), np.nan)
    for gi, bw in enumerate(grid):
        for j in range(int(kfold)):
            test = np.where(fold == j)[0]
            train = np.where(fold != j)[0]
            if len(test) == 0:
                continue
            err[gi, j] = _fold_error(float(bw), train, test)
        # interflex: a fold that failed takes the worst finite fold's value
        for c in range(3):
            colv = err[gi, :, c]
            if np.any(np.isnan(colv)) and not np.all(np.isnan(colv)):
                colv[np.isnan(colv)] = np.nanmax(colv)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        means = np.nanmean(err, axis=1)
    table = pd.DataFrame(
        {
            "bw": grid,
            "num_eff_points": means[:, 0],
            "mse": means[:, 1],
            "mae": means[:, 2],
        }
    )
    score = (
        table["mse" if metric == "mse" else "mae"].to_numpy()
        / table["num_eff_points"].to_numpy()
    )
    if not np.any(np.isfinite(score)):
        raise DataInsufficient(
            "Bandwidth cross-validation produced no finite loss on any candidate.",
            recovery_hint="Pass bw= explicitly or widen bw_grid.",
        )
    pick = int(np.nanargmin(score))
    fold_losses = pd.DataFrame(
        err[:, :, 1 if metric == "mse" else 2],
        columns=[f"fold_{j + 1}" for j in range(int(kfold))],
    )
    fold_losses.insert(0, "bw", grid)
    return {
        "grid": grid,
        "kfold": int(kfold),
        "metric": metric,
        "table": table,
        "fold_losses": fold_losses,
        "fold_sizes": np.bincount(fold, minlength=int(kfold)).tolist(),
        "selected": float(grid[pick]),
        "selected_index": pick,
    }


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------


@records_call("interflex")
@weight_rule("interflex", zero="keep", bad="refuse")
def interflex(
    data: pd.DataFrame,
    y: str,
    d: str,
    x: str,
    z: Optional[Sequence[str]] = None,
    estimator: str = "binning",
    nbins: int = 3,
    cutoffs: Optional[Sequence[float]] = None,
    bw: Optional[float] = None,
    neval: int = 50,
    x_eval: Optional[Sequence[float]] = None,
    weights: Optional[str] = None,
    treat_type: Optional[str] = None,
    wald: bool = True,
    wald_full_moderate: bool = False,
    wald_test: str = "chisq",
    adaptive: bool = True,
    vce: str = "robust",
    n_boot: int = 200,
    seed: Optional[int] = None,
    alpha: float = 0.05,
    cv: bool = False,
    kfold: int = 10,
    bw_grid: Union[int, Sequence[float]] = 30,
    metric: str = "mse",
    random_state: Optional[int] = None,
) -> CausalResult:
    """
    Conditional marginal effects of ``d`` across a moderator ``x``
    (Hainmueller, Mummolo and Xu 2019).

    Parameters
    ----------
    data : pd.DataFrame
    y, d, x : str
        Outcome, treatment (binary 0/1 or continuous) and moderator.
    z : sequence of str, optional
        Additional covariates entering linearly.
    estimator : {'binning', 'linear', 'kernel'}, default 'binning'
    nbins : int, default 3
        Number of moderator bins (cut at sample quantiles) for the
        binning estimator; ``cutoffs`` overrides the quantiles.
    bw : float, optional
        Kernel bandwidth on the moderator's scale (before the adaptive
        density scaling). ``estimator='kernel'`` needs either ``bw`` or
        ``cv=True``, which selects it by interflex's cross-validation
        (``interflex(bw = NULL)``).
    neval : int, default 50
        Evaluation points, equally spaced over the moderator's range.
    x_eval : sequence, optional
        Explicit evaluation points.
    vce : {'robust', 'homoscedastic', 'bootstrap'}, default 'robust'
        Variance construction. ``'robust'`` is the HC1 sandwich
        (interflex's default) and ``'homoscedastic'`` the classical
        covariance for the linear and binning models and the Wald test;
        ``'bootstrap'`` (kernel estimator only) draws nonparametric
        bootstrap standard errors, the linear and binning estimators
        always reporting delta-method SEs.
    weights : str, optional
        Observation weights column. A row with a missing weight is dropped
        with a warning. A row of weight zero has no part in the regressions
        but still counts in the cut points, the evaluation grid and the
        moderator's bandwidth, which R ``interflex`` takes from all rows;
        delete it to keep it out of them. It is not in the residual degrees
        of freedom.
    treat_type : {'discrete', 'continuous'}, optional
        Inferred from ``d`` when omitted (two distinct values = discrete).
    wald : bool, default True
        Report the Wald and LR tests of the linear interaction against
        the binning model (``estimator='binning'`` or ``'linear'``).
    wald_full_moderate : bool, default False
        Whether the Wald / LR tests let the slopes of the covariates ``z``
        change with the moderator too (R ``interflex(full.moderate =
        TRUE)``): ``z`` times ``x``, the bins and both enter the linear and
        the binned model alike, and the test is still that of the ``4 (nbins
        - 1)`` terms of ``d`` and ``x``. ``False`` is the default of R and
        the test of the Stata command. The marginal effects do not depend
        on it.

        .. versionchanged:: 1.64.0
           The default was ``True``, and ``True`` added the covariate terms
           to the binned model only, so that the test mixed the linearity of
           the interaction with that of the covariates (R's p-value was not
           reproduced by either).
    wald_test : {'chisq', 'F'}, default 'chisq'
        Reference distribution of the Wald statistic: chi-square (R
        ``lmtest::waldtest(test = "Chisq")``) or the F distribution with
        the full model's residual degrees of freedom (Stata interflex).
    adaptive : bool, default True
        Kernel estimator only. ``True`` scales the bandwidth at each
        evaluation point by the moderator's density as the R package
        does (``h(x) = bw * sqrt(geometric-mean density / density(x))``);
        ``False`` uses the fixed Gaussian kernel ``phi((X - x)/bw)`` of
        the Stata ``interflex`` command.
    n_boot, seed : int
        Bootstrap replications and seed.
    alpha : float, default 0.05
    cv : bool, default False
        Kernel estimator only: choose ``bw`` by interflex's k-fold
        cross-validation. Observations are split into ``kfold`` folds
        stratified on ``d`` (``interflex:::createFolds``); for every
        candidate bandwidth the local-linear coefficients are fitted on
        the training folds over the evaluation grid (with the training
        sample's moderator density for the adaptive scaling), carried to
        each test observation by linear interpolation between its two
        nearest grid points, and the mean squared (``metric='mse'``) or
        absolute (``'mae'``) prediction error of ``y`` is averaged over
        folds; the bandwidth minimising it, divided by the number of
        evaluation points that produced a fit, is chosen exactly as the
        R package does. Requires ``bw=None``.
    kfold : int, default 10
        Number of folds (interflex ``kfold``).
    bw_grid : int or sequence of float, default 30
        interflex ``grid``: an integer gives that many candidates
        log-spaced from ``range(x)/100`` to ``range(x)``; a sequence is
        used as the grid.
    metric : {'mse', 'mae'}, default 'mse'
        CV loss (interflex ``metric``).
    random_state : int, optional
        Seed for the fold assignment. interflex draws its folds with R's
        stream, so the selection is compared to R statistically (across
        seeds), not byte for byte.

    Returns
    -------
    CausalResult
        ``.estimate`` is the average treatment (discrete ``d``) or
        marginal (continuous ``d``) effect over the sample under the
        chosen estimator; ``.detail`` is the marginal-effect table on
        the evaluation grid (``linear`` / ``kernel``) or at the bin
        medians (``binning``); ``.model_info["tests"]`` carries the
        L-kurtosis of ``x`` and the Wald / LR p-values. With ``cv=True``
        ``.model_info["bw_cv"]`` is the selected bandwidth and
        ``.model_info["cv"]`` holds the grid and the CV ``table``
        (interflex's ``CV.output``: ``bw``, ``num_eff_points``, ``mse``,
        ``mae``) plus the per-fold losses.

    Examples
    --------
    >>> import statspai as sp
    >>> res = sp.interflex(df, y="Y", d="D", x="X",
    ...                    estimator="binning")  # doctest: +SKIP
    >>> res.model_info["tests"]["p_wald"]  # doctest: +SKIP

    References
    ----------
    [@hainmueller2019much]
    """
    if treat_type is not None:
        require_choice(
            treat_type,
            ("discrete", "continuous"),
            argument="treat_type",
            function="interflex",
        )
    estimator = str(estimator).lower()
    if estimator not in {"linear", "binning", "kernel"}:
        raise ValueError("estimator must be 'linear', 'binning', or 'kernel'")
    if vce not in {"robust", "homoscedastic", "bootstrap"}:
        raise ValueError("vce must be 'robust', 'homoscedastic', or 'bootstrap'")
    cv = bool(cv)
    if cv and estimator != "kernel":
        raise MethodIncompatibility(
            "cv=True selects the bandwidth of estimator='kernel' only"
        )
    if cv and bw is not None:
        raise MethodIncompatibility("cv=True chooses bw; do not pass bw= as well")
    if estimator == "kernel" and not cv and (bw is None or float(bw) <= 0):
        raise MethodIncompatibility(
            "estimator='kernel' needs a positive bandwidth bw= (or cv=True to "
            "cross-validate it)",
            recovery_hint="Pass bw= (in units of the moderator), or cv=True.",
            diagnostics={"estimator": estimator, "bw": bw},
        )
    metric = str(metric).lower()
    if metric not in {"mse", "mae"}:
        raise ValueError("metric must be 'mse' or 'mae'")
    if vce == "bootstrap" and estimator != "kernel":
        raise MethodIncompatibility(
            "vce='bootstrap' is available for estimator='kernel'; the linear "
            "and binning estimators report delta-method SEs",
            recovery_hint="Use estimator='kernel' with vce='bootstrap', or keep "
            "the default vce for the linear and binning estimators.",
            diagnostics={"estimator": estimator, "vce": vce},
        )
    cov_type = "homoscedastic" if vce == "homoscedastic" else "robust"
    zc = list(z) if z else []
    cols = [y, d, x, *zc] + ([weights] if weights else [])
    check_columns(
        data,
        {"y": y, "d": d, "x": x, "z": zc, "weights": weights or None},
        function="interflex",
    )
    df = data[cols].dropna().reset_index(drop=True)
    Y = df[y].to_numpy(dtype=float)
    D = df[d].to_numpy(dtype=float)
    X = df[x].to_numpy(dtype=float)
    Z = df[zc].to_numpy(dtype=float) if zc else np.zeros((len(df), 0))
    W = df[weights].to_numpy(dtype=float) if weights else None
    n = len(df)
    if treat_type is None:
        treat_type = "discrete" if len(np.unique(D)) == 2 else "continuous"
    if treat_type == "discrete" and not set(np.unique(D)).issubset({0.0, 1.0}):
        raise ValueError("discrete d must be coded 0/1 (0 = base group)")
    if x_eval is None:
        grid = np.linspace(X.min(), X.max(), int(neval))
    else:
        grid = np.asarray(list(x_eval), dtype=float)
    z_crit = stats.norm.ppf(1 - alpha / 2)

    tests: Dict[str, Any] = {"treat_type": treat_type, "x_lkurtosis": l_kurtosis(X)}
    model_info: Dict[str, Any] = {
        "estimator": estimator,
        "treat_type": treat_type,
        "vcov_type": cov_type,
        "vce": vce,
        "n_obs": int(n),
        "x_eval": grid,
        "covariates": zc,
    }

    # ---- shared: linear interaction model -------------------------------
    Xlin = np.column_stack([np.ones(n), X, D, D * X, Z])
    names_lin = ["(Intercept)", x, d, "DX", *zc]
    b_lin, V_lin, e_lin = _ols(Xlin, Y, W, cov_type)

    # ---- binning design (also needed for the Wald / LR diagnostics) -------
    if cutoffs is None:
        cuts = np.quantile(X, np.linspace(0, 1, nbins + 1))
        cuts = np.unique(cuts)
    else:
        inner = [c for c in cutoffs if X.min() < c < X.max()]
        cuts = np.unique(np.concatenate([[X.min()], inner, [X.max()]]))
    groups = _r_cut_groups(X, cuts)
    bins = sorted(np.unique(groups))
    nb = len(bins)
    x0 = np.array([np.median(X[groups == g]) for g in bins])
    model_info["bins"] = {
        "cutoffs": cuts,
        "medians": x0,
        "counts": np.array([int(np.sum(groups == g)) for g in bins]),
    }

    if wald and estimator in {"linear", "binning"} and nb > 1:
        # Restricted model: Y ~ X + D + DX (+ Z); full model adds, for
        # bins 2..nb, G_i, G_i*X, D*G_i, D*G_i*X. With covariates moderated
        # too, both models hold Z*X and, for the same bins, Z*G_i, Z*G_i*X.
        moved, extra = [], []
        if wald_full_moderate:
            moved += [Z[:, j] * X for j in range(Z.shape[1])]
        for g in bins[1:]:
            Gi = (groups == g).astype(float)
            extra += [Gi, Gi * X, Gi * D, Gi * D * X]
            if wald_full_moderate:
                for j in range(Z.shape[1]):
                    moved += [Gi * Z[:, j], Gi * Z[:, j] * X]
        Xrestricted = np.column_stack([Xlin, *moved])
        Xfull = np.column_stack([Xrestricted, *extra])
        b_full, V_full, e_full = _ols(Xfull, Y, W, cov_type)
        e_restricted = _ols(Xrestricted, Y, W, cov_type)[2] if moved else e_lin
        k0 = Xrestricted.shape[1]
        b_x = b_full[k0:]
        V_x = V_full[k0:, k0:]
        wald_stat, wald_q, _ = wald_or_drop(
            b_x, V_x, "sp.interflex: the Wald test of a linear interaction"
        )
        df_w = len(b_x)
        if str(wald_test).lower() == "f":
            n_rows = n if W is None else int(np.count_nonzero(W))
            df_r = n_rows - Xfull.shape[1]
            p_wald = float(stats.f.sf(wald_stat / max(wald_q, 1), wald_q, df_r))
        elif str(wald_test).lower() == "chisq":
            p_wald = float(stats.chi2.sf(wald_stat, wald_q))
        else:
            raise ValueError("wald_test must be 'chisq' or 'F'")
        ll0 = _gaussian_loglik(e_restricted, W)
        ll1 = _gaussian_loglik(e_full, W)
        lr_stat = 2.0 * (ll1 - ll0)
        p_lr = float(stats.chi2.sf(lr_stat, df_w))
        tests.update(
            {
                "wald_stat": wald_stat,
                "p_wald": p_wald,
                "lr_stat": lr_stat,
                "p_lr": p_lr,
                "df": int(df_w),
                "wald_full_moderate": bool(wald_full_moderate),
                "wald_test": str(wald_test),
            }
        )

    # ---- estimator-specific marginal effects ------------------------------
    if estimator == "linear":
        iD, iDX = 2, 3
        me = b_lin[iD] + b_lin[iDX] * grid
        Vsub = V_lin[np.ix_([iD, iDX], [iD, iDX])]
        se_me = np.sqrt(
            np.array([np.array([1.0, g]) @ Vsub @ np.array([1.0, g]) for g in grid])
        )
        detail = pd.DataFrame({"x": grid, "me": me, "se": se_me})
        # Average effect: over treated observations for a discrete D
        # (interflex's ATE), over all observations for a continuous D (AME).
        mask = D == 1.0 if treat_type == "discrete" else np.ones(n, bool)
        wsub = np.ones(mask.sum()) if W is None else W[mask]
        te = b_lin[iD] + b_lin[iDX] * X[mask]
        avg = float(np.average(te, weights=wsub))
        vec = np.array([1.0, float(np.average(X[mask], weights=wsub))])
        avg_se = float(np.sqrt(vec @ Vsub @ vec))
        model_info.update(
            {
                "coefficients": pd.Series(b_lin, index=names_lin),
                "vcov": pd.DataFrame(V_lin, index=names_lin, columns=names_lin),
            }
        )
    elif estimator == "binning":
        colsb: List[np.ndarray] = []
        namesb: List[str] = []
        for g, m in zip(bins, x0):
            Gi = (groups == g).astype(float)
            colsb += [Gi, Gi * (X - m), Gi * D, Gi * D * (X - m)]
            namesb += [f"G.{g}", f"GX.{g}", f"D.G.{g}", f"DX.G.{g}"]
        if zc:
            colsb += [Z[:, j] for j in range(Z.shape[1])]
            namesb += zc
        Xb = np.column_stack(colsb)
        b_b, V_b, e_b = _ols(Xb, Y, W, cov_type)
        idx = [namesb.index(f"D.G.{g}") for g in bins]
        me = b_b[idx]
        se_me = np.sqrt(np.diag(V_b)[idx])
        detail = pd.DataFrame(
            {
                "bin": bins,
                "x": x0,
                "me": me,
                "se": se_me,
                "n": model_info["bins"]["counts"],
            }
        )
        mask = D == 1.0 if treat_type == "discrete" else np.ones(n, bool)
        wsub = np.ones(mask.sum()) if W is None else W[mask]
        te = np.zeros(n)
        for g, m in zip(bins, x0):
            sel = groups == g
            te[sel] = b_b[namesb.index(f"D.G.{g}")] + b_b[namesb.index(f"DX.G.{g}")] * (
                X[sel] - m
            )
        avg = float(np.average(te[mask], weights=wsub))
        # delta-method SE of the average over the bin coefficients
        grad = np.zeros(len(namesb))
        for g, m in zip(bins, x0):
            sel = (groups == g) & mask
            if sel.any():
                wg = np.ones(sel.sum()) if W is None else W[sel]
                share = wg.sum() / wsub.sum()
                grad[namesb.index(f"D.G.{g}")] += share
                grad[namesb.index(f"DX.G.{g}")] += share * float(
                    np.average(X[sel] - m, weights=wg)
                )
        avg_se = float(np.sqrt(grad @ V_b @ grad))
        model_info.update(
            {
                "coefficients": pd.Series(b_b, index=namesb),
                "vcov": pd.DataFrame(V_b, index=namesb, columns=namesb),
            }
        )
    else:
        base_w = np.ones(n) if W is None else W
        cv_info: Optional[Dict[str, Any]] = None
        if cv:
            cv_info = _kernel_cv(
                Y,
                D,
                X,
                Z,
                base_w,
                grid,
                bw_grid,
                int(kfold),
                metric,
                np.random.default_rng(random_state),
            )
            bw = cv_info["selected"]
        xd, yd, bw_dens = r_density(X, weights=W)
        dens_mean = float(np.exp(np.mean(np.log(yd[yd > 0]))))

        def _local_fit(Yv, Dv, Xv, Zv, wv, x_pt):
            delta = Xv - x_pt
            if adaptive:
                temp = yd[int(np.argmin(np.abs(xd - x_pt)))]
                bw_use = float(bw) * np.sqrt(dens_mean / temp)
            else:
                bw_use = float(bw)
            w = stats.norm.pdf(delta / bw_use) * wv
            if np.any(w == 0):
                w = w + w[w != 0].min()
            Xl = np.column_stack([np.ones(len(Yv)), delta, Dv, Dv * delta, Zv])
            sw = np.sqrt(w)
            beta, *_ = _lstsq(Xl * sw[:, None], Yv * sw, rcond=None)
            return float(beta[2])

        me = np.array([_local_fit(Y, D, X, Z, base_w, g) for g in grid])
        detail = pd.DataFrame({"x": grid, "me": me})
        mask = D == 1.0 if treat_type == "discrete" else np.ones(n, bool)
        wsub = np.ones(mask.sum()) if W is None else W[mask]
        avg = float(np.average(np.interp(X[mask], grid, me), weights=wsub))
        avg_se = None
        se_me = None
        if vce == "bootstrap":
            rng = np.random.default_rng(seed)
            draws = []
            for _ in range(int(n_boot)):
                idx = rng.integers(0, n, n)
                try:
                    draws.append(
                        [
                            _local_fit(Y[idx], D[idx], X[idx], Z[idx], base_w[idx], g)
                            for g in grid
                        ]
                    )
                except np.linalg.LinAlgError:
                    continue
            if len(draws) >= 2:
                arr = np.asarray(draws)
                se_me = arr.std(axis=0, ddof=1)
                detail["se"] = se_me
                avg_draws = [
                    float(np.average(np.interp(X[mask], grid, row), weights=wsub))
                    for row in arr
                ]
                avg_se = float(np.std(avg_draws, ddof=1))
                model_info["n_boot_success"] = len(draws)
        model_info.update(
            {
                "bw": float(bw),
                "adaptive": bool(adaptive),
                "density_bw": bw_dens,
                "density_geometric_mean": dens_mean,
            }
        )
        if cv_info is not None:
            model_info["cv"] = cv_info
            model_info["bw_cv"] = float(bw)

    if se_me is not None:
        detail["ci_lower"] = detail["me"] - z_crit * detail["se"]
        detail["ci_upper"] = detail["me"] + z_crit * detail["se"]
    model_info["tests"] = tests
    model_info["average_effect_label"] = "ATE" if treat_type == "discrete" else "AME"
    ci = (avg - z_crit * avg_se, avg + z_crit * avg_se) if avg_se is not None else None
    pval = (
        float(2 * stats.norm.sf(abs(avg / avg_se)))
        if (avg_se is not None and avg_se > 0)
        else None
    )

    return CausalResult(
        method=f"interflex {estimator} (Hainmueller, Mummolo and Xu 2019)",
        estimand="ATE" if treat_type == "discrete" else "AME",
        estimate=avg,
        se=avg_se,
        pvalue=pval,
        ci=ci,
        alpha=alpha,
        n_obs=int(n),
        detail=detail,
        model_info=model_info,
        _citation_key="interflex",
    )


def interflex_plot(
    result: CausalResult, ax: Any = None, show_hist: bool = True, **kwargs: Any
) -> Any:
    """The interflex figure: marginal effect of ``d`` across ``x`` with its
    confidence band and, below it, the distribution of the moderator.

    Parameters
    ----------
    result : CausalResult
        Output of :func:`interflex`.
    ax : matplotlib Axes, optional
        Draw into an existing axes; a new figure is created otherwise.
    show_hist : bool, default True
        Add the moderator histogram (treated / control) under the curve.

    Returns
    -------
    matplotlib Figure

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> X, Z1 = rng.normal(size=n), rng.normal(size=n)
    >>> D = rng.binomial(1, 0.5, n).astype(float)
    >>> Y = 0.5 + 0.3 * X + D * (1.0 + 0.8 * X) + 0.4 * Z1 + rng.normal(size=n)
    >>> df = pd.DataFrame({"Y": Y, "D": D, "X": X, "Z1": Z1})
    >>> res = sp.interflex(df, y="Y", d="D", x="X", z=["Z1"],
    ...                    estimator="kernel", bw=1.0)
    >>> fig = sp.interflex_plot(res)
    """
    import matplotlib.pyplot as plt

    mi = result.model_info
    det = result.detail
    if ax is None:
        fig, ax = plt.subplots(figsize=kwargs.pop("figsize", (7, 4.5)))
    else:
        fig = ax.figure
    if mi["estimator"] == "binning":
        ax.errorbar(
            det["x"],
            det["me"],
            yerr=1.96 * det["se"],
            fmt="o",
            color="black",
            capsize=3,
        )
    else:
        ax.plot(det["x"], det["me"], color="black")
        if "ci_lower" in det.columns:
            ax.fill_between(
                det["x"], det["ci_lower"], det["ci_upper"], color="grey", alpha=0.3
            )
    ax.axhline(0.0, color="grey", linestyle="--", linewidth=0.8)
    ax.set_xlabel(kwargs.get("xlabel", "moderator"))
    ax.set_ylabel(kwargs.get("ylabel", "marginal effect of treatment"))
    ax.set_title(kwargs.get("title", f"interflex ({mi['estimator']})"))
    if show_hist and "bins" in mi:
        ax2 = ax.twinx()
        ax2.hist(mi["x_eval"], bins=20, alpha=0.0)  # keep axis aligned
        ax2.set_yticks([])
    return fig


CausalResult._CITATIONS["interflex"] = (
    "@article{hainmueller2019much,\n"
    "  title={How Much Should We Trust Estimates from Multiplicative "
    "Interaction Models? Simple Tools to Improve Empirical Practice},\n"
    "  author={Hainmueller, Jens and Mummolo, Jonathan and Xu, Yiqing},\n"
    "  journal={Political Analysis},\n"
    "  volume={27},\n"
    "  number={2},\n"
    "  pages={163--192},\n"
    "  year={2019},\n"
    "  doi={10.1017/pan.2018.46}\n"
    "}"
)
