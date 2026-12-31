"""DML diagnostics: overlap, residual density, balance, and test status.

Provides :func:`dml_diagnostics` returning a :class:`DMLDiagnostics`
report bundling five standard ML-causal diagnostics:

1. **Overlap** — distribution of the cross-fitted propensity (IRM) or
   :math:`D - m̂(X)` residual (PLR). Flags propensity values within
   ``clip`` of 0/1 and ESS-style summaries.
2. **Residual density** — histogram and descriptive moments of the
   centred method-specific series stored by the fit: the PLR outcome
   residual or the IRM score residual. Other methods use a neutral
   stored-residual label.
3. **Covariate balance after residualisation** — for each X_k,
   ``corr(X_k, d_resid)`` and ``corr(X_k, y_resid)``. Large values
   indicate the nuisance learner left structure in the data that the
   orthogonalisation cannot remove.
4. **Nuisance fit** (PLR) -- out-of-fold R2 of each learner next to that of
   a linear regression. A learner that loses to it is badly tuned for the
   data, and its error biases the estimate in a way no standard error
   reports.
5. **Orthogonality status** — explicitly reports that a solved estimating
   equation does not test Neyman orthogonality or identification.

Each diagnostic ships with a ``.plot()`` that produces a publication-
ready 2×2 panel matching the modelsummary / DoubleML defaults.

References
----------
- Chernozhukov V., Chetverikov D., Demirer M., Duflo E., Hansen C.,
  Newey W., Robins J. (2018). "Double/Debiased Machine Learning for
  Treatment and Structural Parameters." *Econometrics Journal* 21(1):
  C1-C68. DOI: 10.1111/ectj.12097.
- Bach P., Kurz M.S., Chernozhukov V., Spindler M., Klaassen S. (2024).
  "DoubleML: An Object-Oriented Implementation of Double Machine
  Learning in R." *Journal of Statistical Software* 108(3).
  DOI: 10.18637/jss.v108.i03.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..core._linalg import lstsq as _lstsq


@dataclass
class DMLDiagnostics(ResultProtocolMixin):
    """Bundled DML diagnostics returned by :func:`dml_diagnostics`.

    Holds the overlap table, residual-balance table, residual-density
    moments, and the orthogonality-test availability for a fitted DML estimator.
    Use ``.summary()`` for the text report and ``.plot()`` for the 2x2
    diagnostic panel.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> n = 400
    >>> x1 = rng.normal(size=n)
    >>> x2 = rng.normal(size=n)
    >>> d = 0.5 * x1 + rng.normal(size=n)
    >>> y = 1.0 * d + x1 + 0.5 * x2 + rng.normal(size=n)
    >>> df = pd.DataFrame({'y': y, 'd': d, 'x1': x1, 'x2': x2})
    >>> fit = sp.dml(df, y='y', treat='d', covariates=['x1', 'x2'],
    ...              model='plr', ml_g='linear', ml_m='linear',
    ...              n_folds=2)
    >>> diag = sp.dml_diagnostics(fit)
    >>> isinstance(diag, sp.DMLDiagnostics)
    True
    >>> diag.method
    'PLR'
    """

    n_obs: int
    method: str  # PLR / IRM / PLIV / IIVM
    estimate: float
    se: float

    # Overlap (PLR: |d_resid| dist; IRM: pscore dist)
    overlap_table: pd.DataFrame
    n_clipped_low: int = 0
    n_clipped_high: int = 0
    overlap_warning: Optional[str] = None

    # Balance after residualisation
    balance_table: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Out-of-fold fit of each nuisance against a linear regression (PLR)
    nuisance_table: pd.DataFrame = field(default_factory=pd.DataFrame)
    nuisance_warning: Optional[str] = None

    # Stored score/residual description
    score_mean: float = 0.0
    score_sd: float = 0.0
    score_skew: float = 0.0
    score_kurtosis: float = 0.0

    # Orthogonality test availability. A solved estimating equation alone
    # supplies neither a Neyman-orthogonality nor an identification test.
    orth_stat: Optional[float] = None
    orth_pvalue: Optional[float] = None
    orth_warning: Optional[str] = None
    orthogonality_status: str = "not_tested"
    orthogonality_reason: str = (
        "A solved estimating equation is not a test of Neyman "
        "orthogonality or identification."
    )
    _overlap_values: np.ndarray = field(
        default_factory=lambda: np.asarray([], dtype=float),
        repr=False,
    )
    _overlap_label: str = ""
    _score: Optional[np.ndarray] = field(default=None, repr=False)
    _score_label: str = "Centered stored residual"

    def summary(self) -> str:
        lines = [
            f"DML Diagnostics — {self.method}",
            "=" * 64,
            f"  Estimate / SE          : {self.estimate:+.4f} / {self.se:.4f}",
            f"  N observations         : {self.n_obs:,}",
            "",
            "[Overlap]",
            self.overlap_table.round(4).to_string(),
        ]
        if self.overlap_warning:
            lines.append(f"  ⚠ {self.overlap_warning}")
        lines += [
            "",
            "[Score / residual description]",
            f"  Series    : {self._score_label}",
            f"  Mean      : {self.score_mean:+.4f}",
            f"  SD        : {self.score_sd:.4f}",
            f"  Skew      : {self.score_skew:+.4f}",
            f"  Kurtosis  : {self.score_kurtosis:.4f}",
            "",
            "[Orthogonality]",
            f"  Orthogonality: {self.orthogonality_status.replace('_', ' ')}",
            f"  Reason: {self.orthogonality_reason}",
        ]
        if self.orth_warning:
            lines.append(f"  ⚠ {self.orth_warning}")
        if not self.nuisance_table.empty:
            lines += [
                "",
                "[Nuisance fit, out of fold]",
                self.nuisance_table.round(4).to_string(index=False),
            ]
            if self.nuisance_warning:
                lines.append(f"  ⚠ {self.nuisance_warning}")
        if not self.balance_table.empty:
            lines += [
                "",
                "[Balance after residualisation]",
                self.balance_table.round(4).to_string(index=False),
            ]
        return "\n".join(lines)

    def __repr__(self) -> str:  # pragma: no cover
        return self.summary()

    def plot(self, figsize: Any = (10.0, 8.0), bins: int = 30) -> Any:
        """Render a 2×2 publication-style diagnostic panel.

        Top-left  : overlap histogram (propensity for IRM, |D-resid| for PLR).
        Top-right : score-density histogram with N(0,σ̂²) overlay.
        Bottom-left: balance bar chart (corr with each residualised covariate).
        Bottom-right: Q-Q plot of standardised score vs N(0,1).
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError as e:  # pragma: no cover
            raise ImportError("matplotlib required for DMLDiagnostics.plot()") from e

        fig, axes = plt.subplots(2, 2, figsize=figsize)
        ax_ov, ax_sc, ax_bal, ax_qq = axes.ravel()

        # Overlap
        ov = self._overlap_values
        ax_ov.hist(ov, bins=bins, color="#1f77b4", edgecolor="white")
        ax_ov.set_title(f"Overlap: {self._overlap_label}")
        ax_ov.set_xlabel(self._overlap_label)
        ax_ov.set_ylabel("Frequency")
        if self.overlap_warning:
            ax_ov.text(
                0.02,
                0.98,
                self.overlap_warning,
                transform=ax_ov.transAxes,
                va="top",
                fontsize=8,
                color="#d62728",
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"),
            )

        # Centered residual density + normal overlay
        psi = self._score
        if psi is not None:
            ax_sc.hist(
                psi,
                bins=bins,
                density=True,
                color="#2ca02c",
                edgecolor="white",
                alpha=0.7,
            )
            x_grid = np.linspace(np.min(psi), np.max(psi), 200)
            ax_sc.plot(
                x_grid,
                stats.norm.pdf(x_grid, 0, self.score_sd),
                color="#1f77b4",
                lw=1.5,
                label="N(0, σ̂)",
            )
            ax_sc.legend(loc="upper right", fontsize=8)
            ax_sc.set_title(f"{self._score_label} density")
            ax_sc.set_xlabel(self._score_label)

        # Balance
        if not self.balance_table.empty:
            bal = self.balance_table.set_index("variable")
            x = np.arange(len(bal))
            width = 0.35
            ax_bal.bar(
                x - width / 2,
                bal["corr_d_resid"],
                width=width,
                label=r"corr($X_k$, $\tilde D$)",
                color="#1f77b4",
            )
            ax_bal.bar(
                x + width / 2,
                bal["corr_y_resid"],
                width=width,
                label=r"corr($X_k$, $\tilde Y$)",
                color="#ff7f0e",
            )
            ax_bal.axhline(0, color="#333", lw=0.6)
            ax_bal.set_xticks(x)
            ax_bal.set_xticklabels(bal.index, rotation=45, ha="right", fontsize=8)
            ax_bal.set_title("Residual-balance check")
            ax_bal.set_ylabel("Correlation")
            ax_bal.legend(loc="best", fontsize=8)

        # Q-Q plot
        if psi is not None:
            stats.probplot(psi, dist="norm", plot=ax_qq)
            ax_qq.set_title("Score Q-Q (vs. Normal)")

        fig.tight_layout()
        return fig, axes


#: A nuisance is flagged when the linear regression's squared error is lower
#: by at least this share and by this many standard errors of the paired
#: difference (one-sided 5%).
_LINEAR_GAIN = 0.01
_LINEAR_Z = 1.645


def _nuisance_fit(
    info: Dict[str, Any], y_resid: np.ndarray, d_resid: np.ndarray
) -> Any:
    """Out-of-fold R2 of the PLR nuisances and of a linear regression.

    The residuals of the fit (its last repetition) are the learner's
    out-of-fold errors. The linear regression is cross-fitted here on the
    same folds and compared row by row, so a learner that is itself linear
    shows no difference. Skipped (empty table) where unweighted errors of
    independent rows are not what the fit was about: other models, clusters,
    weights, survey designs; and with too many covariates for a
    least-squares fit to mean anything.
    """
    empty = pd.DataFrame(), None
    y, d, X = info.get("_Y"), info.get("_T"), info.get("_X_design")
    fold = info.get("_fold")
    if (
        str(info.get("dml_model", "")).upper() != "PLR"
        or any(v is None for v in (y, d, X, fold))
        or info.get("cluster") is not None
        or info.get("survey_design") is not None
        or (info.get("diagnostics") or {}).get("weighted")
    ):
        return empty
    X = np.asarray(X, dtype=float)
    n = len(y_resid)
    fold = np.asarray(fold)
    if X.ndim != 2 or X.shape[0] != n or fold.shape != (n,):
        return empty
    labels, size = np.unique(fold, return_counts=True)
    if 2 * (X.shape[1] + 1) > n - size.max():
        return empty
    # Columns of order one, so that the rank decision of lstsq does not
    # depend on their units.
    centre, scale = X.mean(axis=0), X.std(axis=0)
    A = np.column_stack([np.ones(n), (X - centre) / np.where(scale > 0, scale, 1.0)])
    rows: List[Dict[str, Any]] = []
    flagged: List[str] = []
    for label, arg, target, resid in [
        ("outcome", "ml_g", y, y_resid),
        ("treatment", "ml_m", d, d_resid),
    ]:
        target = np.asarray(target, dtype=float).ravel()
        total = float(np.mean((target - target.mean()) ** 2))
        if target.size != n or total <= 0:
            return empty
        fitted = np.empty(n)
        for j in labels:
            train = fold != j
            beta = _lstsq(A[train], target[train], rcond=None)[0]
            fitted[~train] = A[~train] @ beta
        gain = resid**2 - (target - fitted) ** 2
        spread = float(gain.std(ddof=1)) / np.sqrt(n)
        z = float(gain.mean()) / spread if spread > 0 else 0.0
        mse = float(np.mean(resid**2))
        r2, r2_linear = 1 - mse / total, 1 - (mse - float(gain.mean())) / total
        better = bool(z > _LINEAR_Z and gain.mean() > _LINEAR_GAIN * mse)
        rows.append(
            {
                "nuisance": label,
                "learner": info.get(arg),
                "r2": r2,
                "r2_linear": r2_linear,
                "z_linear_better": z,
                "linear_better": better,
            }
        )
        if better:
            flagged.append(
                f"the {label} (R2 {r2_linear:.2f} against {r2:.2f} for "
                f"{arg}={info.get(arg)})"
            )
    warning = None
    if flagged:
        warning = (
            "A linear regression predicts "
            + " and ".join(flagged)
            + " better out of fold. The learner is over- or under-fitted on "
            "these data, which biases the estimate and which the standard "
            "error does not show. Compare with short stacking (ml_g='stack', "
            "ml_m='stack', the default) or tune it by this R2 (for boosting, "
            "the number of trees)."
        )
    return pd.DataFrame(rows), warning


def dml_diagnostics(result: Any, clip: float = 0.02) -> DMLDiagnostics:
    """Build a :class:`DMLDiagnostics` report from a DML CausalResult.

    Parameters
    ----------
    result : CausalResult
        Result returned by :func:`statspai.dml.dml`. Must include the
        post-fit residuals (``model_info['_y_resid']``,
        ``model_info['_d_resid']``); for IRM, additionally the propensity
        ``model_info['diagnostics']['pscore_min']`` etc. are surfaced.
    clip : float, default 0.02
        For IRM-style overlap: count units with propensity within
        ``[0, clip] ∪ [1-clip, 1]`` as overlap-violating.

    Returns
    -------
    DMLDiagnostics
        For ``model='plr'`` without weights, clusters or a survey design,
        ``nuisance_table`` compares the out-of-fold R2 of each learner with
        that of a linear regression cross-fitted on the same rows, and
        ``nuisance_warning`` says so when the linear regression is better by
        at least 1% of the squared error and 1.645 standard errors of the
        difference. The check needs no knowledge of the truth. It does not
        clear a learner that passes: a structure that both miss, such as an
        interaction, stays invisible.

        .. versionadded:: 1.68
           ``nuisance_table`` and ``nuisance_warning``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> n = 400
    >>> x1 = rng.normal(size=n)
    >>> x2 = rng.normal(size=n)
    >>> d = 0.5 * x1 + rng.normal(size=n)
    >>> y = 1.0 * d + x1 + 0.5 * x2 + rng.normal(size=n)
    >>> df = pd.DataFrame({'y': y, 'd': d, 'x1': x1, 'x2': x2})
    >>> fit = sp.dml(df, y='y', treat='d', covariates=['x1', 'x2'],
    ...              model='plr', ml_g='linear', ml_m='linear',
    ...              n_folds=2)
    >>> diag = sp.dml_diagnostics(fit)
    >>> diag.n_obs
    400
    >>> diag.method
    'PLR'
    >>> diag.orth_pvalue is None
    True
    >>> text = diag.summary()  # overlap / score / balance report
    """
    info = result.model_info or {}
    method = info.get("dml_model", "DML")
    y_resid = info.get("_y_resid")
    d_resid = info.get("_d_resid")
    pscore = info.get("_pscore")
    if y_resid is None or d_resid is None:
        raise ValueError(  # pragma: no cover
            "dml_diagnostics requires post-fit residuals on the result "
            "(re-fit with current statspai.dml; residuals are stored in "
            "model_info['_y_resid'] / ['_d_resid'])."
        )
    y_resid = np.asarray(y_resid, dtype=float).ravel()
    d_resid = np.asarray(d_resid, dtype=float).ravel()
    n = len(y_resid)

    # ---- Overlap ----
    if pscore is not None:
        pscore = np.asarray(pscore, dtype=float).ravel()
        overlap_label = "Estimated propensity ê(X)"
        overlap_values = pscore
        n_low = int(np.sum(pscore < clip))
        n_high = int(np.sum(pscore > 1 - clip))
        ov_table = pd.DataFrame(
            {
                "quantile": ["min", "p1", "p10", "median", "p90", "p99", "max"],
                "value": [
                    float(np.min(pscore)),
                    float(np.quantile(pscore, 0.01)),
                    float(np.quantile(pscore, 0.10)),
                    float(np.median(pscore)),
                    float(np.quantile(pscore, 0.90)),
                    float(np.quantile(pscore, 0.99)),
                    float(np.max(pscore)),
                ],
            }
        )
        overlap_warning = None
        if n_low + n_high > 0:
            overlap_warning = (
                f"{n_low + n_high} units ({(n_low + n_high) / n * 100:.1f}%) "
                f"have propensity outside [{clip}, {1 - clip}]."
            )
    else:
        overlap_label = r"Treatment residual $|D - \hat m(X)|$"
        overlap_values = np.abs(d_resid)
        n_low = 0
        n_high = 0
        ov_table = pd.DataFrame(
            {
                "quantile": ["min", "p10", "median", "p90", "max"],
                "value": [
                    float(np.min(overlap_values)),
                    float(np.quantile(overlap_values, 0.10)),
                    float(np.median(overlap_values)),
                    float(np.quantile(overlap_values, 0.90)),
                    float(np.max(overlap_values)),
                ],
            }
        )
        overlap_warning = None

    # ---- Stored residual description ----
    # Retain the historical centered values and descriptive moments without
    # interpreting their mechanically zero mean as an identifying restriction.
    psi = y_resid - float(np.mean(y_resid))
    score_mean = float(np.mean(psi))
    score_sd = float(np.std(psi, ddof=1))
    score_skew = float(stats.skew(psi)) if score_sd > 0 else 0.0
    score_kurt = float(stats.kurtosis(psi)) if score_sd > 0 else 0.0

    method_key = str(method).upper()
    if method_key == "IRM":
        score_label = "Centered IRM score residual"
    elif method_key == "PLR":
        score_label = "Centered PLR outcome residual"
    else:
        score_label = f"Centered {method} stored residual"

    # ---- Balance ----
    rows: List[Dict[str, Any]] = []
    X_design = info.get("_X_design")
    cov_names = info.get("_covariate_names")
    if X_design is not None and cov_names:
        X = np.asarray(X_design, dtype=float)
        for j, name in enumerate(cov_names):
            xk = X[:, j]
            sd_xk = np.std(xk)
            if sd_xk == 0:
                rows.append(
                    {"variable": name, "corr_d_resid": 0.0, "corr_y_resid": 0.0}
                )
                continue  # pragma: no cover
            cd = float(np.corrcoef(xk, d_resid)[0, 1])
            cy = float(np.corrcoef(xk, y_resid)[0, 1])
            rows.append(
                {
                    "variable": name,
                    "corr_d_resid": cd,
                    "corr_y_resid": cy,
                }
            )
    bal_table = pd.DataFrame(rows)
    nuisance_table, nuisance_warning = _nuisance_fit(info, y_resid, d_resid)

    diag = DMLDiagnostics(
        n_obs=n,
        method=method,
        estimate=float(result.estimate),
        se=float(result.se),
        overlap_table=ov_table,
        n_clipped_low=n_low,
        n_clipped_high=n_high,
        overlap_warning=overlap_warning,
        balance_table=bal_table,
        nuisance_table=nuisance_table,
        nuisance_warning=nuisance_warning,
        score_mean=score_mean,
        score_sd=score_sd,
        score_skew=score_skew,
        score_kurtosis=score_kurt,
    )
    diag._overlap_values = overlap_values
    diag._overlap_label = overlap_label
    diag._score = psi
    diag._score_label = score_label
    return diag
