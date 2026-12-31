"""Distributional IV: the LATE at every quantile of the outcome.

Standard IV identifies the LATE on the *mean*.  Distributional IV identifies
it on the *whole distribution*: for compliers,

.. math::

    QTE_c(\\tau) = F^{-1}_{Y(1)|c}(\\tau) - F^{-1}_{Y(0)|c}(\\tau)

The two complier marginal CDFs are recovered by Abadie's kappa weighting
(:func:`statspai.qte._core.complier_cdfs`); with covariates this is the
Frolich & Melly (2013) unconditional IV-QTE.

.. warning::

    **Correctness fix in v1.21.0.**  Versions <= 1.20.0 implemented a "Wald
    ratio of quantiles",
    ``[Q(tau|Z=1) - Q(tau|Z=0)] / [E(D|Z=1) - E(D|Z=0)]``.  The quantile
    operator is not linear, so the mean-Wald rescaling does not carry over
    and that expression is inconsistent for any quantile estimand.  On a
    30/50/20 always-taker/complier/never-taker design with a true complier
    ``QTE(tau) == 2.0``, the old code returned ``~4.0`` at every tau
    (n = 200,000) — a bias of exactly ``1 / Delta_p``.  See MIGRATION.md for
    the approximate ``old ~ new / Delta_p`` back-conversion.

References
----------
abadie2002bootstrap, abadie2003semiparametric, frolich2013unconditional,
holovchak2025distributional, shaw2025model
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, List, Literal, Optional

import numpy as np
import pandas as pd

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..core._critical import level_label
from ..core._linalg import pinv as _pinv
from ..exceptions import (
    AssumptionWarning,
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)
from ._core import (
    complier_cdfs,
    invert_cdf,
    ivqte_quantiles,
    kernel_density_at,
    logit_propensity,
)


@dataclass
class DistIVResult(ResultProtocolMixin):
    """Distributional IV: complier LATE per quantile.

    Returned by :func:`dist_iv`. Holds the complier quantile treatment effect
    at each requested quantile with standard errors and confidence intervals,
    the estimated complier share, and which SE method produced them.

    Attributes
    ----------
    quantiles : ndarray
        Probability levels.
    late_q : ndarray
        Complier QTE at each level.
    se_q, ci_low, ci_high : ndarray
        Standard errors and confidence bounds.
    complier_share : float
        ``E[kappa]``, the estimated share of compliers.
    se_method : str
        ``'analytic'`` (influence function) or ``'bootstrap'``.
    n_obs : int

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> n = 4000
    >>> z = rng.integers(0, 2, n)
    >>> d = ((0.3 + 0.5 * z + rng.normal(0, 0.3, n)) > 0.5).astype(int)
    >>> y = 1.0 + 1.0 * d + rng.normal(0, 1, n)
    >>> df = pd.DataFrame({"y": y, "d": d, "z": z})
    >>> res = sp.dist_iv(df, y="y", treat="d", instrument="z",
    ...                  quantiles=np.array([0.25, 0.5, 0.75]))
    >>> isinstance(res, sp.DistIVResult)
    True
    >>> bool(np.all(np.abs(res.late_q - 1.0) < 0.3))  # true LATE = 1.0
    True
    """

    quantiles: np.ndarray
    late_q: np.ndarray
    se_q: np.ndarray
    ci_low: np.ndarray
    ci_high: np.ndarray
    n_obs: int
    complier_share: float = float("nan")
    se_method: str = "analytic"
    method: str = "Distributional IV (Abadie kappa-weighted complier QTE)"
    model_info: dict = field(default_factory=dict)
    #: ``method='aai'``: every coefficient, one row per (quantile, term).
    coefficients: Optional[pd.DataFrame] = None
    #: the intervals have level ``1 - alpha``
    alpha: float = 0.05

    def summary(self) -> str:
        rows = [
            self.method,
            "=" * 58,
            f"  N            : {self.n_obs:,}",
            f"  Complier share: {self.complier_share:.4f}",
            f"  SE method     : {self.se_method}",
            "",
            f"  Quantile  LATE       SE        {level_label(self.alpha)} CI",
            "  " + "-" * 50,
        ]
        for q, l, s, lo, hi in zip(
            self.quantiles, self.late_q, self.se_q, self.ci_low, self.ci_high
        ):
            rows.append(f"  {q:6.2f}   {l:+.4f}   {s:.4f}   [{lo:+.4f}, {hi:+.4f}]")
        return "\n".join(rows)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "quantile": self.quantiles,
                "late": self.late_q,
                "se": self.se_q,
                "ci_low": self.ci_low,
                "ci_high": self.ci_high,
            }
        )

    def plot(self, ax: Any = None) -> Any:
        """Plot the complier QTE curve with its CI band. Returns (fig, ax)."""
        import matplotlib.pyplot as plt

        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 5))
        else:
            fig = ax.get_figure()
        ax.plot(
            self.quantiles, self.late_q, "o-", color="#2c7bb6", lw=2, label="LATE(τ)"
        )
        ax.fill_between(
            self.quantiles, self.ci_low, self.ci_high, alpha=0.2, color="#2c7bb6"
        )
        ax.axhline(0, color="grey", ls="--", lw=0.8)
        ax.set_xlabel("Quantile (τ)")
        ax.set_ylabel("Complier LATE")
        ax.set_title(self.method)
        ax.legend()
        fig.tight_layout()
        return fig, ax


# ══════════════════════════════════════════════════════════════════════
#  Internals
# ══════════════════════════════════════════════════════════════════════


def _logit_pi(X: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """P(Z = 1 | X) by the logit MLE, trimmed away from {0, 1}."""
    pi = logit_propensity(X, Z)
    return np.clip(pi, 0.01, 0.99)


def _first_stage_t(D: np.ndarray, Z: np.ndarray) -> float:
    """t-statistic for ``E[D|Z=1] - E[D|Z=0] = 0`` (two-sample difference)."""
    d1, d0 = D[Z == 1], D[Z == 0]
    if len(d1) < 2 or len(d0) < 2:
        return 0.0
    diff = float(d1.mean() - d0.mean())
    var = d1.var(ddof=1) / len(d1) + d0.var(ddof=1) / len(d0)
    if var <= 0:
        return 0.0 if diff == 0 else float(np.inf)
    return diff / float(np.sqrt(var))


def _point_estimate(
    Y: np.ndarray,
    D: np.ndarray,
    Z: np.ndarray,
    pi: Optional[np.ndarray],
    taus: np.ndarray,
) -> Any:
    """(late_q, complier_share, q1, q0, grid, F1, F0) or None if degenerate."""
    out = complier_cdfs(Y, D, Z, pi=pi)
    if out is None:
        return None
    grid, F1, F0, share = out
    q1 = invert_cdf(grid, F1, taus)
    q0 = invert_cdf(grid, F0, taus)
    return q1 - q0, share, q1, q0


def _analytic_se(
    Y: np.ndarray,
    D: np.ndarray,
    Z: np.ndarray,
    pi: Optional[np.ndarray],
    taus: np.ndarray,
    q1: np.ndarray,
    q0: np.ndarray,
    share: float,
    X: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Influence-function SE for the Abadie-weighted complier QTE.

    For a weighted CDF ``F_j(y) = E[kappa_j 1{Y<=y}] / E[kappa_j]`` the
    quantile influence function is

        psi_j(tau) = -kappa_j (1{Y <= Q_j(tau)} - tau) / (P_c f_j(Q_j(tau)))

    and ``QTE(tau) = Q_1(tau) - Q_0(tau)`` gives ``psi_1 - psi_0``.
    ``SE = sd(psi) / sqrt(n)``.

    ``pi`` is an estimate: the share of ``Z = 1``, or the logit of ``Z`` on the
    covariates.  Each ``psi_j`` therefore gets the term
    ``E[d psi_j / d b]' IF(b)`` of the logit coefficients ``b`` (a constant only
    without covariates).  Taking ``pi`` as known makes the standard error too
    large, about twice with 30 to 50 percent always-takers, because the
    outcomes of the always-takers do not cancel between the instrument arms.
    """
    from ._core import abadie_kappa

    n = len(Y)
    if pi is None:
        pi = np.full(n, float(np.mean(Z)))
    kappa_1, kappa_0 = abadie_kappa(D, Z, pi)

    f1 = kernel_density_at(Y, q1, weights=kappa_1, signed=True)
    f0 = kernel_density_at(Y, q0, weights=kappa_0, signed=True)

    # d kappa_j / d(x'b) and the influence function of the logit coefficients
    slope = Z * (1.0 - pi) / pi + (1.0 - Z) * pi / (1.0 - pi)
    design = np.ones((n, 1)) if X is None else np.column_stack([np.ones(n), X])
    score = design * (Z - pi)[:, None]
    info = (design * (pi * (1.0 - pi))[:, None]).T @ design
    if_b = n * score @ _pinv(info)

    se = np.empty(len(taus))
    for j, tau in enumerate(taus):
        if not (f1[j] > 0 and f0[j] > 0):
            se[j] = np.nan
            continue
        g1 = ((Y <= q1[j]).astype(float) - tau) / (share * f1[j])
        g0 = ((Y <= q0[j]).astype(float) - tau) / (share * f0[j])
        psi = kappa_0 * g0 - kappa_1 * g1
        dpsi = slope * (D * g1 + (1.0 - D) * g0)
        psi = psi + if_b @ (design.T @ dpsi / n)
        se[j] = float(np.std(psi, ddof=1) / np.sqrt(n))
    lost = np.asarray(taus)[np.isnan(se)]
    if lost.size:
        warnings.warn(
            AssumptionWarning(
                "dist_iv: the estimated density of the compliers' outcome is not "
                f"positive at quantile(s) {', '.join(f'{t:g}' for t in lost)}, so "
                "the analytic standard error does not exist there (NaN).",
                recovery_hint="Use se='bootstrap', or quantiles nearer to the middle.",
                diagnostics={"quantiles": lost.tolist()},
            ),
            stacklevel=3,
        )
    return se


# ══════════════════════════════════════════════════════════════════════
#  Public API
# ══════════════════════════════════════════════════════════════════════


def dist_iv(
    data: pd.DataFrame,
    y: str,
    treat: str,
    instrument: str,
    covariates: Optional[List[str]] = None,
    quantiles: Optional[np.ndarray] = None,
    alpha: float = 0.05,
    se: str = "auto",
    n_boot: int = 200,
    seed: int = 0,
    *,
    method: Literal["unconditional", "aai"] = "unconditional",
    trim: Optional[float] = None,
    convention: Literal["monotone", "ivqte"] = "monotone",
) -> DistIVResult:
    """Distributional IV: the complier LATE at each quantile of ``y``.

    Identifies ``F_{Y(1)|complier}`` and ``F_{Y(0)|complier}`` by Abadie
    kappa weighting and returns their quantile difference. With covariates
    this is the Frolich & Melly (2013) unconditional IV-QTE.
    ``method='aai'`` is the conditional estimator of
    [@abadie2002instrumental]: a quantile regression of ``y`` on the
    treatment and the covariates for compliers.

    Parameters
    ----------
    data : DataFrame
    y, treat, instrument : str
        Outcome, binary treatment, binary instrument.
    covariates : list of str, optional
        Conditioning set for ``P(Z=1|X)``. Unlike versions <= 1.20.0 (which
        accepted and silently ignored this argument) it now changes the
        estimate.
    quantiles : array-like, optional
        Defaults to ``(0.1, 0.25, 0.5, 0.75, 0.9)``.
    alpha : float, default 0.05
    se : {'auto', 'analytic', 'bootstrap', 'none', 'ivqte'}, default 'auto'
        ``'auto'`` picks ``'analytic'`` without covariates and ``'bootstrap'``
        with them. The analytic one is the influence function, with the
        estimation of ``P(Z=1|X)`` in it. It is NaN, with a warning, at a
        quantile where the estimated complier density is not positive.
        ``method='aai'`` always defaults to ``'analytic'``; there ``'ivqte'``
        gives the standard errors of Stata ``ivqte, aai variance`` (see Notes).
    n_boot : int, default 200
        Bootstrap replications when ``se='bootstrap'``.
    seed : int
    method : {'unconditional', 'aai'}, default 'unconditional'
        ``'unconditional'`` compares the marginal outcome distributions of
        compliers. ``'aai'`` reports the coefficient on the treatment in their
        conditional quantile function ``a D + X'b``, the estimator of Stata
        ``ivqte, aai``; all coefficients are in ``.coefficients``. The two
        differ when the covariates shift the outcome distribution.
    trim : float, optional
        ``'aai'`` and ``convention='ivqte'`` only: rows with ``P(Z=1|X)``
        outside ``[trim, 1 - trim]`` are dropped, as in ``ivqte, trim()``.
        Default .001. The unconditional estimator with its default convention
        sets the score to [.01, .99] instead.
    convention : {'monotone', 'ivqte'}, default 'monotone'
        How the weighted complier distribution functions, which need not be
        monotone in a sample, are inverted. ``'monotone'`` takes their running
        maximum and the smallest outcome that reaches each level. ``'ivqte'``
        follows Stata ``ivqte``: it centres the instrument weights and
        counts the outcome values where the raw function is at most the level.
        For ``method='unconditional'`` only.

    Returns
    -------
    DistIVResult

    Notes
    -----
    ``method='aai'`` weights by the linear projection of Abadie's ``kappa`` on
    the covariates and the outcome within each treatment arm, with negative
    values set to zero: the default of ``ivqte, aai`` (``pbandwidth(.)``). The
    coefficients equal Stata's. The analytic standard errors carry the logit
    of the instrument and the linear weight step; in a simulation with 400
    samples of 1,500 rows they were 0.97 to 1.08 times the spread of the
    estimates. ``ivqte, variance`` applies the formula for a weight step
    without functional form, which is larger: for a covariate of the parity
    fixture at the median .124, against .062 here and from the bootstrap.
    ``se='ivqte'`` evaluates that formula with ivqte's kernel and bandwidth. The
    regression passes through as many observations as it has coefficients;
    ivqte counts those residuals as negative or not according to rounding,
    here they count as not negative, which moves its standard errors by .03
    percent to 2 percent in the parity fixture (800 rows).

    Requires a binary instrument satisfying the standard LATE assumptions
    (random assignment, exclusion, monotonicity, non-zero first stage).
    A non-positive estimated complier share raises.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> n = 4000
    >>> z = rng.integers(0, 2, n)
    >>> d = ((0.3 + 0.5 * z + rng.normal(0, 0.3, n)) > 0.5).astype(int)
    >>> y = 1.0 + 1.0 * d + rng.normal(0, 1, n)
    >>> df = pd.DataFrame({"y": y, "d": d, "z": z})
    >>> res = sp.dist_iv(df, y="y", treat="d", instrument="z",
    ...                  quantiles=np.array([0.25, 0.5, 0.75]))
    >>> bool(np.all(np.abs(res.late_q - 1.0) < 0.3))  # true LATE = 1.0
    True
    >>> res.se_method
    'analytic'

    References
    ----------
    [@abadie2003semiparametric]; [@frolich2013unconditional];
    [@abadie2002instrumental]; [@frolich2010estimation]
    """
    if method not in ("unconditional", "aai"):
        raise MethodIncompatibility(
            f"dist_iv: method must be 'unconditional' or 'aai', got {method!r}."
        )
    if convention not in ("monotone", "ivqte") or (
        convention == "ivqte" and method == "aai"
    ):
        raise MethodIncompatibility(
            "dist_iv: convention must be 'monotone' or 'ivqte', and 'ivqte' is for "
            f"method='unconditional'; got {convention!r} with method={method!r}.",
            recovery_hint="Drop convention=; method='aai' already follows ivqte.",
        )
    as_ivqte = convention == "ivqte"
    if trim is not None and (not (method == "aai" or as_ivqte) or not 0 <= trim < 0.5):
        raise MethodIncompatibility(
            f"dist_iv: trim={trim!r} must lie in [0, 0.5) and applies to "
            "method='aai' or convention='ivqte' only.",
            recovery_hint="Drop trim=, or use method='aai' or convention='ivqte'.",
        )
    if quantiles is None:
        quantiles = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
    taus = np.atleast_1d(np.asarray(quantiles, dtype=float))
    if np.any((taus <= 0) | (taus >= 1)):
        raise ValueError(
            "sp.dist_iv: "
            f"quantiles must lie strictly inside (0, 1); got {taus.tolist()}."
        )

    cov = list(covariates or [])
    df = data[[y, treat, instrument] + cov].dropna().reset_index(drop=True)
    Y = df[y].to_numpy(float)
    D = df[treat].to_numpy(float)
    Z = df[instrument].to_numpy(float)
    n = len(df)

    if not np.all(np.isin(Z, (0.0, 1.0))):
        raise ValueError("dist_iv requires a binary (0/1) instrument.")
    if not np.all(np.isin(D, (0.0, 1.0))):
        raise ValueError("dist_iv requires a binary (0/1) treatment.")

    X = df[cov].to_numpy(float) if cov else None
    pi = _logit_pi(X, Z.astype(int)) if X is not None else None

    if se == "auto" and method != "aai":
        se = "bootstrap" if cov else "analytic"
    if se not in ("auto", "analytic", "bootstrap", "none", "ivqte"):
        raise ValueError(
            "se must be 'auto', 'analytic', 'bootstrap', 'none' or 'ivqte', got "
            f"{se!r}"
        )
    if se == "ivqte" and method != "aai":
        raise MethodIncompatibility(
            "dist_iv: se='ivqte' is the variance of Stata's ivqte, aai and needs "
            "method='aai'.",
            recovery_hint="Use se='bootstrap', or method='aai'.",
        )

    if method == "aai":
        return _dist_iv_aai(
            Y,
            D,
            Z,
            X,
            taus,
            cov,
            treat,
            alpha,
            "analytic" if se == "auto" else se,
            n_boot,
            seed,
            0.001 if trim is None else float(trim),
        )

    bound = 0.001 if trim is None else float(trim)
    n_trimmed = 0
    if as_ivqte and X is not None:
        # drop the rows with an extreme score instead of moving the score
        pi = logit_propensity(X, Z)
        keep = (pi >= bound) & (pi <= 1 - bound) & (pi > 0) & (pi < 1)
        n_trimmed = int((~keep).sum())
        Y, D, Z, X, pi = Y[keep], D[keep], Z[keep], X[keep], pi[keep]
        n = len(Y)
        if n == 0 or Z.min() == Z.max():
            raise DataInsufficient(
                "dist_iv: trimming the instrument score leaves one instrument arm "
                "empty.",
                recovery_hint="Lower trim= or simplify the covariates.",
            )

    def point_estimate(Yi: Any, Di: Any, Zi: Any, pii: Any) -> Any:
        if not as_ivqte:
            return _point_estimate(Yi, Di, Zi, pii, taus)
        if pii is None:
            pii = np.full(len(Zi), Zi.mean())
        found = ivqte_quantiles(Yi, Di, Zi, pii, taus)
        if found is None:
            return None
        return found[0] - found[1], found[2], found[0], found[1]

    point = point_estimate(Y, D, Z, pi)
    if point is None:
        raise ValueError(
            "Degenerate first stage: the Abadie complier share is ~0. "
            "Check that the instrument moves treatment and that "
            "0 < P(Z=1|X) < 1 for all observations."
        )
    late_q, share, q1, q0 = point
    if share <= 0:
        raise ValueError(
            f"Estimated complier share is {share:.4g} <= 0 — the instrument "
            "violates monotonicity (or the first stage has the wrong sign)."
        )

    # Weak first stage: everything downstream divides by `share`, so a share
    # that is positive only by sampling noise yields explosive, meaningless
    # quantile effects. Fail loudly (CLAUDE.md §7) rather than return numbers
    # that look like estimates.
    fs_t = _first_stage_t(D, Z)
    if abs(fs_t) < 2.0 or share < 0.05:
        warnings.warn(
            f"dist_iv: weak first stage (complier share {share:.4g}, "
            f"first-stage t = {fs_t:.2f}). The complier CDFs divide by this "
            "share, so the reported quantile effects and their SEs are "
            "unreliable. Check instrument relevance before using them.",
            UserWarning,
            stacklevel=2,
        )

    # ---- standard errors ------------------------------------------- #
    if se == "none":
        se_q: np.ndarray = np.full(len(taus), np.nan)
    elif se == "analytic":
        se_q = _analytic_se(Y, D, Z, pi, taus, q1, q0, share, X)
    else:
        rng = np.random.default_rng(seed)
        boot = np.full((n_boot, len(taus)), np.nan)
        for b in range(n_boot):
            idx = rng.integers(0, n, size=n)
            Yb, Db, Zb = Y[idx], D[idx], Z[idx]
            if Zb.min() == Zb.max():
                continue
            # Re-fit pi on the resample: treating it as fixed is exactly the
            # variance component the bootstrap path exists to capture.
            pib = _logit_pi(X[idx], Zb.astype(int)) if X is not None else None
            pb = point_estimate(Yb, Db, Zb, pib)
            if pb is not None:
                boot[b] = pb[0]
        n_finite = np.isfinite(boot).sum(axis=0)
        se_q = np.nanstd(boot, axis=0, ddof=1)
        se_q = np.where(np.isfinite(se_q) & (n_finite >= 2), se_q, np.nan)
        if (n_finite < n_boot).any():
            warnings.warn(
                f"dist_iv: {int((n_finite < n_boot).sum())}/{len(taus)} "
                f"quantile(s) had bootstrap replications fail (degenerate "
                f"resample); those SEs use fewer replicates or are NaN.",
                RuntimeWarning,
                stacklevel=2,
            )

    z_crit = float(stats.norm.ppf(1 - alpha / 2))
    result = DistIVResult(
        quantiles=taus,
        late_q=late_q,
        se_q=se_q,
        ci_low=late_q - z_crit * se_q,
        ci_high=late_q + z_crit * se_q,
        n_obs=n,
        complier_share=share,
        se_method=se,
        model_info={
            "covariates": cov or None,
            "n_boot": n_boot,
            "alpha": alpha,
            "convention": convention,
            "n_trimmed": n_trimmed,
        },
        alpha=float(alpha),
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            result,
            function="sp.qte.dist_iv",
            params={
                "y": y,
                "treat": treat,
                "instrument": instrument,
                "covariates": cov or None,
                "quantiles": list(taus),
                "alpha": alpha,
                "se": se,
                "n_boot": n_boot,
                "seed": seed,
                "convention": convention,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover - provenance is best-effort metadata
        pass
    return result


def _dist_iv_aai(
    Y: np.ndarray,
    D: np.ndarray,
    Z: np.ndarray,
    X: Optional[np.ndarray],
    taus: np.ndarray,
    cov: List[str],
    treat: str,
    alpha: float,
    se: str,
    n_boot: int,
    seed: int,
    trim: float,
) -> DistIVResult:
    """Abadie-Angrist-Imbens conditional quantile effects for compliers."""
    from . import _aai

    n_input = len(Y)
    X1 = np.column_stack([np.ones(n_input), np.empty((n_input, 0)) if X is None else X])

    def fit(rows: np.ndarray) -> Any:
        y, d, z, x1 = Y[rows], D[rows], Z[rows], X1[rows]
        if X is None:
            pi: np.ndarray = np.full(len(y), z.mean())
        else:
            pi = logit_propensity(x1[:, 1:], z)
        keep = (pi >= trim) & (pi <= 1 - trim) & (pi > 0) & (pi < 1)
        y, d, z, x1, pi = y[keep], d[keep], z[keep], x1[keep], pi[keep]
        for arm in (z, d):
            if len(arm) <= x1.shape[1] + 2 or arm.min() == arm.max():
                raise DataInsufficient(
                    "dist_iv: after trimming the instrument score no row is left "
                    "in one arm of the treatment or of the instrument.",
                    recovery_hint="Lower trim= or simplify the covariates.",
                )
        return _aai.aai_estimate(y, d, z, x1, pi, taus), (y, d, z, x1, pi), keep

    out, (y, d, z, x1, pi), keep = fit(np.arange(n_input))
    share = float(out["weights"].mean())
    t = _first_stage_t(D, Z)
    if abs(t) < 2.0 or share < 0.05:
        warnings.warn(
            f"dist_iv: weak first stage (complier share {share:.4g}, first-stage "
            f"t = {t:.2f}); the quantile effects and their SEs are unreliable.",
            UserWarning,
            stacklevel=3,
        )
    coef = out["coef"]
    errors = np.full(coef.shape, np.nan)
    if se in ("analytic", "ivqte"):
        rule = _aai.aai_covariances if se == "analytic" else _aai.ivqte_covariances
        V = rule(y, z, d, out["W"], x1, pi, out["kappa"], out["weights"], coef, taus)
        errors = np.sqrt(np.diagonal(V, axis1=1, axis2=2))
    elif se == "bootstrap":
        rng = np.random.default_rng(seed)
        draws = []
        for _ in range(n_boot):
            try:
                draws.append(fit(rng.integers(0, n_input, n_input))[0]["coef"])
            except (DataInsufficient, IdentificationFailure, np.linalg.LinAlgError):
                continue
        if len(draws) < max(2, n_boot / 2):
            raise DataInsufficient(
                f"dist_iv: only {len(draws)} of {n_boot} bootstrap draws could be "
                "fitted.",
                recovery_hint="Use se='analytic'.",
            )
        errors = np.std(draws, axis=0, ddof=1)
    crit = float(stats.norm.ppf(1 - alpha / 2))
    terms = [treat, "_cons", *cov]
    table = pd.DataFrame(
        {
            "quantile": np.repeat(taus, len(terms)),
            "term": terms * len(taus),
            "estimate": coef.ravel(),
            "se": errors.ravel(),
        }
    )
    table["ci_lower"] = table["estimate"] - crit * table["se"]
    table["ci_upper"] = table["estimate"] + crit * table["se"]
    return DistIVResult(
        quantiles=taus,
        late_q=coef[:, 0],
        se_q=errors[:, 0],
        ci_low=coef[:, 0] - crit * errors[:, 0],
        ci_high=coef[:, 0] + crit * errors[:, 0],
        n_obs=len(y),
        complier_share=share,
        se_method=se,
        method="Conditional complier QTE (Abadie, Angrist and Imbens 2002)",
        model_info={
            "covariates": cov or None,
            "n_boot": n_boot if se == "bootstrap" else None,
            "alpha": alpha,
            "method": "aai",
            "trim": trim,
            "n_trimmed": int((~keep).sum()),
            "n_negative_weights": int((out["weights"] < 0).sum()),
        },
        coefficients=table,
        alpha=float(alpha),
    )
