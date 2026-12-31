"""Measurement-error correction for a regressor labelled by an LLM.

When the regressor of an OLS regression comes from an LLM (or any
imperfect classifier) rather than from a human, its coefficient is
biased, usually toward zero.  This module corrects it by regression
calibration on a human-validated subset: it estimates how the human
label moves with the LLM label and rescales the coefficient.

This is not design-based supervised learning (DSL), the estimator of
Egami, Hinck, Stewart & Wei (2023).  DSL builds a doubly robust
pseudo-label from the known probability that each document was sampled
for human coding, and stays valid when the LLM's errors depend on the
outcome or on the covariates.  The correction here needs two assumptions
that DSL does not: the LLM's error is unrelated to the outcome given the
true label (non-differential), and the validated rows are representative
of the full sample.

The module has three correction paths:

* **Binary treatment.**  Under non-differential error,
  ``E[Y | T_obs]`` moves with ``T_obs`` only through
  ``P(T_true = 1 | T_obs)``, so

      β_obs = [P(T_true=1 | T_obs=1) - P(T_true=1 | T_obs=0)] · β_true.

  Both predictive values are estimated on the human-validated subset
  and the naive coefficient is divided by their difference.  The
  difference equals ``1 - p_01 - p_10`` (with
  ``p_01 = P(T_obs=1 | T_true=0)``, ``p_10 = P(T_obs=0 | T_true=1)``)
  only when ``T_obs`` and ``T_true`` have the same variance, i.e. a
  balanced treatment with symmetric error rates; in general
  ``λ = (1 - p_01 - p_10) · Var(T_true) / Var(T_obs)``.  ``p_01`` and
  ``p_10`` are still reported as diagnostics.

  With covariates the divisor is the slope of the human label on the LLM
  label given the covariates, estimated on the validated rows.

* **Multi-class treatment** (``K ≥ 3``) — inverse-confusion-matrix
  correction.  The KxK confusion matrix ``M[i, j] = P(T_obs=j |
  T_true=i)`` and the validation-set marginals ``π[i] = P(T_true=i)``
  pin down the conditional distribution
  ``Q[i, j] = P(T_true=i | T_obs=j)`` via Bayes.  Under non-
  differential measurement error,

      θ_obs = T · θ_true,

  where ``θ`` collects the dummy-coded coefficients and ``T`` is a
  KxK transformation built from ``Q`` (intercept and K-1 contrasts).
  Recovering ``θ_true = T⁻¹ θ_obs`` yields per-class corrected
  contrasts; the head-line ``.estimate`` uses the smallest non-
  reference class and the full vector ships in ``.detail``.  With
  covariates the true-class dummies are imputed from a linear calibration
  on the validated rows and the outcome regression is run on them.

* **Continuous score.**  Regression calibration (Fuller 1987; Carroll et
  al. 2006).

``method='hausman'`` is the historical name of the two discrete paths.
Hausman, Abrevaya & Scott-Morton (1998) treat a misclassified *outcome*,
where the attenuation is ``1 - p_01 - p_10``.

Standard-error options
----------------------
The first-order standard error divides ``se_naive`` by the same
attenuation (binary) or applies the linear transformation ``T⁻¹`` to
the naive covariance (multi-class).  Both ignore validation-set
sampling noise, which is of the same order.

1. The reported ``se`` / ``ci`` are the delta-method ones: the
   first-order SE times ``model_info['se_inflation_factor']`` (>= 1),
   which adds the sampling variance of the validation-set quantities.
   The first-order versions are kept in
   ``model_info['first_order_se']`` / ``model_info['first_order_ci']``.
2. ``bootstrap=True`` — joint resample of the full sample
   (validation rows + unlabeled rows), re-run the entire correction
   pipeline ``n_bootstrap`` times, and report bias-corrected
   percentile-bootstrap CIs.  Replaces ``.ci`` / ``.se`` on the
   returned object; the first-order versions remain available in
   ``model_info['first_order_se']`` / ``model_info['first_order_ci']``.

References
----------
Related work, not implemented here:

Egami, N., Hinck, M., Stewart, B.M., & Wei, H. (2023). "Using imperfect
surrogates for downstream inference: Design-based supervised learning
for social science applications of large language models."  *Advances in
Neural Information Processing Systems 36 (NeurIPS 2023)*.
arXiv:2306.04746. [@egami2023imperfect]

Methods used or discussed above:

Hausman, J., Abrevaya, J., & Scott-Morton, F. (1998). "Misclassification
of the dependent variable in a discrete-response setting."  *Journal of
Econometrics*, 87, 239–269. [@hausman1998misclassification]

Fuller, W. A. (1987). *Measurement Error Models*.  New York: John Wiley
& Sons. doi:10.1002/9780470316665. [@fuller1987measurement]

Carroll, R. J., Ruppert, D., Stefanski, L. A., & Crainiceanu, C. M.
(2006). *Measurement Error in Nonlinear Models: A Modern Perspective*
(2nd ed.). Chapman and Hall/CRC. doi:10.1201/9781420010138.
[@carroll2006measurement]

Spearman, C. (1904). "The Proof and Measurement of Association between
Two Things."  *The American Journal of Psychology*, 15(1), 72–101.
doi:10.2307/1412159. [@spearman1904proof]
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._deferred import stats as sp_stats
from ..core._call_record import records_call
from ..core.results import CausalResult
from ..exceptions import MethodIncompatibility, NumericalInstability
from ._common import ols_hc1

__all__ = ["llm_annotator_correct", "LLMAnnotatorResult"]


# ----------------------------------------------------------------------
# Result container
# ----------------------------------------------------------------------


class LLMAnnotatorResult(CausalResult):
    """Output of :func:`llm_annotator_correct`.

    Inherits the agent-native CausalResult API.  Adds annotator-specific
    fields ``naive_estimate``, ``correction_factor``, and
    ``annotator_diagnostics`` (false-positive / false-negative rates,
    validation-set size, agreement rate, optional confusion matrix and
    inflation factor) on the instance.

    Examples
    --------
    Normally returned by ``sp.llm_annotator_correct`` (which calls an
    LLM annotator); the result object itself is a plain CausalResult
    subclass and can be inspected directly:

    >>> import statspai as sp
    >>> res = sp.LLMAnnotatorResult(
    ...     method='llm_annotator_correct', estimand='ATE',
    ...     estimate=0.42, se=0.08, pvalue=0.001, ci=(0.26, 0.58),
    ...     alpha=0.05, n_obs=500, naive_estimate=0.30, naive_se=0.06,
    ...     correction_factor=1.4,
    ...     annotator_diagnostics={'agreement': 0.9, 'n_validation': 100},
    ... )
    >>> round(float(res.estimate), 2)
    0.42
    >>> isinstance(res, sp.CausalResult)
    True
    """

    def __init__(
        self,
        *,
        method: str,
        estimand: str,
        estimate: float,
        se: float,
        pvalue: float,
        ci: tuple,
        alpha: float,
        n_obs: int,
        naive_estimate: float,
        naive_se: float,
        correction_factor: float,
        annotator_diagnostics: Dict[str, Any],
        detail: Optional[pd.DataFrame] = None,
        model_info: Optional[Dict[str, Any]] = None,
    ):
        # Flatten annotator diagnostics into model_info so they show up
        # via CausalResult's inherited `.diagnostics` property; also
        # keep the self-contained sub-dict for explicit access.
        flat = dict(annotator_diagnostics)
        mi = dict(model_info or {})
        mi.update(flat)
        mi["llm_annotator_diagnostics"] = dict(annotator_diagnostics)
        super().__init__(
            method=method,
            estimand=estimand,
            estimate=estimate,
            se=se,
            pvalue=pvalue,
            ci=ci,
            alpha=alpha,
            n_obs=n_obs,
            detail=detail,
            model_info=mi,
        )
        self.naive_estimate = float(naive_estimate)
        self.naive_se = float(naive_se)
        self.correction_factor = float(correction_factor)
        self.annotator_diagnostics = dict(annotator_diagnostics)

    # Own layout without the base class's digits= / fmt= precision options;
    # passing them raises TypeError rather than being ignored.
    def summary(  # type: ignore[override]
        self,
        alpha: Optional[float] = None,
    ) -> str:  # pragma: no cover (cosmetic)
        d = self.annotator_diagnostics
        n_classes = d.get("n_classes", 2)
        continuous = d.get("annotation_type") == "continuous"
        lines = [
            "LLMAnnotatorResult",
            "=" * 60,
            f"  Method            : {self.method}",
            f"  Estimand          : {self.estimand}",
            (
                "  Annotation type   : continuous score"
                if continuous
                else f"  N classes         : {n_classes}"
            ),
            f"  Naive estimate    : {self.naive_estimate:.4f} "
            f"(SE = {self.naive_se:.4f})",
            f"  Correction factor : {self.correction_factor:.4f}",
            f"  Corrected estimate: {self.estimate:.4f} " f"(SE = {self.se:.4f})",
            f"  {(1 - self.alpha) * 100:g}% CI            : "
            f"[{self.ci[0]:.4f}, {self.ci[1]:.4f}]",
            f"  p-value           : {self.pvalue:.4f}",
            f"  N obs             : {self.n_obs}",
            f"  Validation N      : {d.get('n_validation', 'NA')}",
        ]
        if continuous:
            lines.append(
                f"  Reliability λ     : {d.get('reliability', float('nan')):.4f}"
            )
            lines.append(
                f"  Calibration slope : "
                f"{d.get('calibration_slope', float('nan')):.4f} "
                f"(R² = {d.get('calibration_r2', float('nan')):.3f})"
            )
        else:
            lines.append(
                f"  Agreement rate    : {d.get('agreement', float('nan')):.4f}"
            )
        if n_classes == 2 and not continuous:
            lines.append(f"  P(T_obs=1|T=0)    : " f"{d.get('p_01', float('nan')):.4f}")
            lines.append(f"  P(T_obs=0|T=1)    : " f"{d.get('p_10', float('nan')):.4f}")
        infl = d.get("se_inflation_factor")
        if infl is not None and np.isfinite(infl):
            lines.append(
                f"  SE inflation      : x{infl:.3f} "
                "(apply for validation-set-aware SE)"
            )
        se_corr = d.get("se_correction", "first_order")
        lines.append(f"  SE correction     : {se_corr}")
        if d.get("status"):
            lines.append(f"  Status            : {d['status']}")
        return "\n".join(lines)


# ----------------------------------------------------------------------
# Input validation + frame assembly
# ----------------------------------------------------------------------


def _validate_inputs(
    annotations_llm: pd.Series,
    annotations_human: Optional[pd.Series],
    outcome: Optional[pd.Series],
    covariates: Optional[pd.DataFrame],
) -> None:
    if annotations_human is None:
        from ..exceptions import DataInsufficient

        raise DataInsufficient(
            "annotations_human is required for measurement-error "
            "correction. Pass a Series with NaN where the human label "
            "is missing."
        )
    if outcome is None:
        raise ValueError("outcome series is required.")


def _build_frames(
    annotations_llm: pd.Series,
    annotations_human: pd.Series,
    outcome: pd.Series,
    covariates: Optional[pd.DataFrame],
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Return (full_sample_df, validation_df, covariate_columns).

    ``full_sample_df`` contains every row with non-NaN T_llm, y, and
    covariates. ``validation_df`` is the further subset whose human
    label is also non-NaN.
    """
    df = pd.DataFrame(
        {
            "T_llm": annotations_llm.values,
            "T_human": annotations_human.values,
            "y": outcome.values,
        }
    )
    if covariates is not None:
        cov_arr = covariates.reset_index(drop=True)
        for c in cov_arr.columns:
            df[f"_cov_{c}"] = cov_arr[c].values
    cov_cols = [c for c in df.columns if c.startswith("_cov_")]

    use_full = df.dropna(subset=["T_llm", "y"]).copy()
    if cov_cols:
        use_full = use_full[use_full[cov_cols].notna().all(axis=1)]
    if cov_cols and len(use_full) >= 2:
        # A covariate that the others reproduce adds no information. It is
        # left out here with a note, so that every regression below counts
        # the parameters it really estimates.
        from ..core._collinear import drop_collinear_names

        use_full[cov_cols] = use_full[cov_cols].astype(np.float64)
        names = {c: c[len("_cov_") :] for c in cov_cols}
        kept, _ = drop_collinear_names(
            use_full[cov_cols].rename(columns=names),
            [names[c] for c in cov_cols],
            "sp.llm_annotator_correct",
            stacklevel=4,
        )
        cov_cols = [f"_cov_{c}" for c in kept]
    if len(use_full) < 20:
        from ..exceptions import DataInsufficient

        raise DataInsufficient(
            f"At least 20 rows required for the OLS step; got " f"{len(use_full)}."
        )

    val = use_full.dropna(subset=["T_human"]).copy()
    if len(val) < 30:
        from ..exceptions import DataInsufficient

        raise DataInsufficient(
            f"At least 30 validation rows (with both LLM and human "
            f"labels) recommended for stable correction; got {len(val)}."
        )
    return use_full, val, cov_cols


# ----------------------------------------------------------------------
# Naive OLS with HC1 SEs (binary T_llm regressor or K-1 dummies)
# ----------------------------------------------------------------------


def _ols_hc1(
    X: np.ndarray,
    y: np.ndarray,
    treat_idx: Sequence[int] = (1,),
    vce: str = "hc1",
) -> Tuple[np.ndarray, np.ndarray]:
    """OLS with an HC1 or classical covariance; see :func:`ols_hc1`."""
    beta, cov, _ = ols_hc1(
        X,
        y,
        treat_idx,
        not_identified="sp.llm_annotator_correct: the label is constant or an "
        "exact linear combination of the covariates, so its coefficient is "
        "not identified.",
        recovery_hint="Drop the covariate that reproduces the label.",
        classical=vce == "classical",
    )
    return beta, cov


def _design_binary(
    df: pd.DataFrame, cov_cols: List[str]
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Design matrix for binary path: [1, T_llm, X]. Returns (X, y,
    treat_idx)."""
    n = len(df)
    cov_mat = df[cov_cols].astype(np.float64).values if cov_cols else np.zeros((n, 0))
    X = np.hstack(
        [
            np.ones((n, 1)),
            df["T_llm"].astype(np.float64).values.reshape(-1, 1),
            cov_mat,
        ]
    )
    y = df["y"].astype(np.float64).values
    return X, y, 1  # treatment column index


def _design_multiclass(
    df: pd.DataFrame, cov_cols: List[str], classes: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Design matrix for K-class path: [1, D_1, ..., D_{K-1}, X].

    Reference category is ``classes[0]`` (the smallest label).  Returns
    ``(X, y, treat_idx)`` where ``treat_idx`` is a length-(K-1) array
    of column positions for the treatment dummies.
    """
    n = len(df)
    K = len(classes)
    t_obs = df["T_llm"].values
    dummies = np.zeros((n, K - 1), dtype=np.float64)
    for k in range(1, K):
        dummies[:, k - 1] = (t_obs == classes[k]).astype(np.float64)
    cov_mat = df[cov_cols].astype(np.float64).values if cov_cols else np.zeros((n, 0))
    X = np.hstack(
        [
            np.ones((n, 1)),
            dummies,
            cov_mat,
        ]
    )
    y = df["y"].astype(np.float64).values
    treat_idx = np.arange(1, K)  # columns for D_1..D_{K-1}
    return X, y, treat_idx


# ----------------------------------------------------------------------
# Confusion matrix + transformation
# ----------------------------------------------------------------------


def _confusion(val: pd.DataFrame, classes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute the K x K confusion matrix M[i,j] = P(T_obs=j | T_true=i)
    and validation marginals ``π[i] = P(T_true=i)``.

    Both human and LLM labels are aligned to ``classes`` order.  Empty
    rows of ``M`` (a true class never observed in validation) raise.
    """
    K = len(classes)
    th = val["T_human"].values
    tl = val["T_llm"].values
    M = np.zeros((K, K))
    pi = np.zeros(K)
    for i, ci in enumerate(classes):
        mask_i = th == ci
        n_i = int(mask_i.sum())
        pi[i] = n_i / len(val)
        if n_i == 0:
            from ..exceptions import DataInsufficient

            raise DataInsufficient(
                f"Validation sample lacks the class {ci!r} of T_human "
                "(every true class must appear at least once)."
            )
        for j, cj in enumerate(classes):
            M[i, j] = float(((th == ci) & (tl == cj)).sum() / n_i)
    return M, pi


def _bayes_posterior(M: np.ndarray, pi: np.ndarray) -> np.ndarray:
    """Compute Q[i, j] = P(T_true=i | T_obs=j) via Bayes' rule.

    ``Q.shape == M.shape``.  Columns of ``Q`` sum to 1.  If a column of
    ``M`` is identically zero (a class never produced by the LLM), the
    corresponding ``Q`` column is left as zeros — downstream callers
    must ensure such classes do not appear in the OLS dummy set.
    """
    p_obs = pi @ M  # P(T_obs = j) for each j
    Q = np.zeros_like(M)
    for j in range(M.shape[1]):
        if p_obs[j] > 0:
            Q[:, j] = M[:, j] * pi / p_obs[j]
    return Q


def _coef_transform(Q: np.ndarray) -> np.ndarray:
    """Build the (K x K) coefficient transformation T such that
    ``θ_obs = T @ θ_true`` when the regressors are an intercept + K-1
    dummies for non-reference classes (reference = class 0).

    Block layout::

        T[0, 0] = 1
        T[0, i+1] = Q[i, 0]                  for i = 1..K-1
        T[k, 0] = 0                          for k = 1..K-1
        T[k, i+1] = Q[i, k] - Q[i, 0]        for k, i = 1..K-1
    """
    K = Q.shape[0]
    T = np.zeros((K, K))
    T[0, 0] = 1.0
    for i in range(1, K):
        T[0, i] = Q[i, 0]
    for k in range(1, K):
        for i in range(1, K):
            T[k, i] = Q[i, k] - Q[i, 0]
    return T


def _partial_calibration_slope(
    val: pd.DataFrame, cov_cols: List[str], t_true: np.ndarray, vce: str = "hc1"
) -> Tuple[float, float]:
    """Coefficient on ``T_llm`` (and its variance) in the validation
    regression ``T_human ~ [1, T_llm, X]``."""
    n_val = len(val)
    X_cal = np.hstack(
        [
            np.ones((n_val, 1)),
            val["T_llm"].astype(np.float64).values[:, None],
            val[cov_cols].astype(np.float64).values,
        ]
    )
    if n_val <= X_cal.shape[1]:
        from ..exceptions import DataInsufficient

        raise DataInsufficient(
            f"The calibration regression needs more validation rows "
            f"({n_val}) than parameters ({X_cal.shape[1]}).",
            recovery_hint="Label more rows by hand or drop covariates.",
        )
    gamma, cov_gamma = _ols_hc1(X_cal, t_true, vce=vce)
    return float(gamma[1]), float(max(cov_gamma[1, 1], 0.0))


# ----------------------------------------------------------------------
# Binary correction (Hausman 1998)
# ----------------------------------------------------------------------


def _correct_binary(
    use_full: pd.DataFrame,
    val: pd.DataFrame,
    cov_cols: List[str],
    alpha: float,
    vce: str = "hc1",
) -> Dict[str, Any]:
    """Binary-T Hausman correction. Returns a dict with the result
    payload (estimate, se, ci, pvalue, naive_*, diagnostics, detail).
    """
    val_t_human = val["T_human"].astype(int).values
    val_t_llm = val["T_llm"].astype(int).values
    n_human0 = int((val_t_human == 0).sum())
    n_human1 = int((val_t_human == 1).sum())
    if n_human0 == 0 or n_human1 == 0:
        from ..exceptions import DataInsufficient

        raise DataInsufficient(
            "Validation sample lacks both human-label classes "
            "(need at least one row each of T_human=0 and T_human=1)."
        )
    p_01 = float(((val_t_human == 0) & (val_t_llm == 1)).sum() / n_human0)
    p_10 = float(((val_t_human == 1) & (val_t_llm == 0)).sum() / n_human1)
    n_llm0 = int((val_t_llm == 0).sum())
    n_llm1 = int((val_t_llm == 1).sum())
    if n_llm0 == 0 or n_llm1 == 0:
        from ..exceptions import DataInsufficient

        raise DataInsufficient(
            "Validation sample lacks both LLM-label classes "
            "(need at least one row each of T_llm=0 and T_llm=1)."
        )
    # The attenuation of a coefficient on a misclassified *regressor* is
    # the gap in predictive values, P(T=1 | T_obs=1) - P(T=1 | T_obs=0).
    # 1 - p_01 - p_10 is the attenuation for a misclassified *outcome*;
    # the two agree only when Var(T_obs) = Var(T_true).
    ppv = float(val_t_human[val_t_llm == 1].mean())
    q0 = float(val_t_human[val_t_llm == 0].mean())
    correction_factor = ppv - q0
    var_lambda = ppv * (1.0 - ppv) / n_llm1 + q0 * (1.0 - q0) / n_llm0
    if vce == "classical" and not cov_cols:
        # the pooled residual variance of T_human ~ T_llm in place of the
        # two binomial ones
        var_lambda = _partial_calibration_slope(
            val, [], val_t_human.astype(np.float64), vce
        )[1]
    if cov_cols:
        # With covariates in the outcome regression the attenuation of
        # the coefficient on T_obs is the *partial* slope of T_true on
        # T_obs given the covariates (the linear projection of T_true on
        # [1, T_obs, X]), not the unconditional gap in predictive values:
        # Y = a + b T + c'X + e with e orthogonal to (T_obs, X) projects
        # onto (1, T_obs, X) as a + b L[T | T_obs, X] + c'X. Through
        # 1.60.0 the unconditional gap was used here too, which leaves
        # the estimate attenuated whenever the covariates predict the
        # treatment.
        correction_factor, var_lambda = _partial_calibration_slope(
            val, cov_cols, val_t_human.astype(np.float64), vce
        )
    if correction_factor <= 0:
        from ..exceptions import IdentificationFailure

        raise IdentificationFailure(
            f"Predictive values (P(T=1|T_obs=1)={ppv:.3f}, "
            f"P(T=1|T_obs=0)={q0:.3f}; p_01={p_01:.3f}, "
            f"p_10={p_10:.3f}; calibration slope "
            f"{correction_factor:.3f}) imply the LLM label has no information "
            "about the true treatment. "
            "Correction is not identified; consider re-prompting the "
            "LLM or hand-labelling."
        )
    agreement = float((val_t_llm == val_t_human).mean())

    X, y, treat_idx = _design_binary(use_full, cov_cols)
    n = len(use_full)
    beta, cov = _ols_hc1(X, y, vce=vce)
    se_naive = float(np.sqrt(max(cov[treat_idx, treat_idx], 0.0)))
    naive_estimate = float(beta[treat_idx])

    corrected_estimate = naive_estimate / correction_factor
    corrected_se = se_naive / abs(correction_factor)

    # Validation-set inflation (delta method).  beta = b / lambda, so
    # Var adds beta^2 Var(lambda_hat) / lambda^2; the two predictive
    # values come from disjoint validation rows, binomial each.
    var_p01 = p_01 * (1.0 - p_01) / max(n_human0, 1)
    var_p10 = p_10 * (1.0 - p_10) / max(n_human1, 1)
    extra_var = (corrected_estimate**2) * var_lambda / correction_factor**2
    base_var = corrected_se**2
    if base_var > 0:
        infl = float(np.sqrt(1.0 + extra_var / base_var))
    else:
        infl = float("nan")

    diag: Dict[str, Any] = {
        "p_01": p_01,
        "p_10": p_10,
        "p_01_se": float(np.sqrt(var_p01)),
        "p_10_se": float(np.sqrt(var_p10)),
        "ppv": ppv,
        "p_true1_given_obs0": q0,
        "correction_factor": float(correction_factor),
        "calibration": (
            "partial slope of T_human on T_llm given the covariates"
            if cov_cols
            else "P(T=1 | T_obs=1) - P(T=1 | T_obs=0)"
        ),
        "agreement": agreement,
        "n_validation": int(len(val)),
        "n_full": int(n),
        "n_classes": 2,
        "classes": [0, 1],
        "se_inflation_factor": infl,
        "se_correction": "first_order",
    }
    return {
        "estimate": corrected_estimate,
        "se": corrected_se,
        "naive_estimate": naive_estimate,
        "naive_se": se_naive,
        "correction_factor": float(correction_factor),
        "diag": diag,
        "detail": None,
    }


# ----------------------------------------------------------------------
# Multi-class correction (inverse confusion matrix)
# ----------------------------------------------------------------------


def _correct_multiclass(
    use_full: pd.DataFrame,
    val: pd.DataFrame,
    cov_cols: List[str],
    classes: np.ndarray,
    alpha: float,
    vce: str = "hc1",
) -> Dict[str, Any]:
    """K-class inverse-confusion-matrix correction.  Returns a payload
    dict; ``estimate`` corresponds to the smallest non-reference class
    (``classes[1]``), and the full per-class corrected vector ships in
    ``detail``.
    """
    K = len(classes)
    M, pi = _confusion(val, classes)
    Q = _bayes_posterior(M, pi)
    T = _coef_transform(Q)
    try:
        T_inv = np.linalg.inv(T)
    except np.linalg.LinAlgError as exc:
        from ..exceptions import IdentificationFailure

        raise IdentificationFailure(
            "Coefficient transformation matrix is singular "
            f"({exc}). LLM labels are uninformative about T_true; "
            "correction is not identified."
        )
    # Numerical guard: if T's smallest singular value is tiny relative
    # to its largest, treat as ill-conditioned (near-unidentified).
    sv = np.linalg.svd(T, compute_uv=False)
    if sv.min() / max(sv.max(), 1e-300) < 1e-8:
        from ..exceptions import IdentificationFailure

        raise IdentificationFailure(
            f"Coefficient transformation matrix is near-singular "
            f"(cond={sv.max() / max(sv.min(), 1e-300):.2e}); "
            "the LLM is essentially uninformative for some class."
        )

    X, y, treat_idx = _design_multiclass(use_full, cov_cols, classes)
    n = len(use_full)
    beta, cov = _ols_hc1(X, y, treat_idx.tolist(), vce)

    # Build the K-vector θ_obs = [α; β_1; ...; β_{K-1}] from the OLS
    # coefficients (intercept + K-1 dummies; covariates trail).
    theta_obs = np.empty(K)
    theta_obs[0] = beta[0]
    for k in range(1, K):
        theta_obs[k] = beta[treat_idx[k - 1]]

    # Selection matrix S (KxP) so that θ_obs = S @ beta — covariate
    # coefficients are *not* affected by the correction (non-
    # differential ME assumption); we only transform [α; β_1..β_{K-1}].
    P = X.shape[1]
    S = np.zeros((K, P))
    S[0, 0] = 1.0
    for k in range(1, K):
        S[k, treat_idx[k - 1]] = 1.0

    cov_theta_obs = S @ cov @ S.T
    cov_theta_true = T_inv @ cov_theta_obs @ T_inv.T
    theta_true = T_inv @ theta_obs

    naive_betas = theta_obs[1:].copy()  # K-1 contrasts
    corrected_betas = theta_true[1:].copy()
    se_betas_naive = np.sqrt(np.maximum(np.diag(cov_theta_obs)[1:], 0.0))
    se_betas_corrected = np.sqrt(np.maximum(np.diag(cov_theta_true)[1:], 0.0))
    if cov_cols:
        # With covariates the map from true to observed contrasts is the
        # linear projection of the true-class dummies on [1, observed
        # dummies, X], not the unconditional posterior Q (see
        # _correct_binary). Regression calibration: fit that projection
        # on the validation rows, impute the dummies for every row and
        # run the outcome regression on the imputed dummies. Without
        # covariates the projection is saturated and equals Q, so the
        # two routes coincide; through 1.60.0 the unconditional route was
        # used with covariates as well.
        X_val, _, _ = _design_multiclass(val, cov_cols, classes)
        if len(val) <= X_val.shape[1]:
            from ..exceptions import DataInsufficient

            raise DataInsufficient(
                f"The calibration regression needs more validation rows "
                f"({len(val)}) than parameters ({X_val.shape[1]}).",
                recovery_hint="Label more rows by hand or drop covariates.",
            )
        th_val = val["T_human"].values
        D_true = np.column_stack(
            [(th_val == classes[k]).astype(np.float64) for k in range(1, K)]
        )
        Gamma = np.column_stack(
            [_ols_hc1(X_val, d, treat_idx.tolist())[0] for d in D_true.T]
        )
        X_rc = X.copy()
        X_rc[:, treat_idx] = X @ Gamma
        beta_rc, cov_rc = _ols_hc1(X_rc, y, treat_idx.tolist(), vce)
        corrected_betas = beta_rc[treat_idx].copy()
        se_betas_corrected = np.sqrt(np.maximum(np.diag(cov_rc)[treat_idx], 0.0))

    # Headline contrast: smallest non-reference class.
    head_idx = 0
    naive_estimate = float(naive_betas[head_idx])
    se_naive = float(se_betas_naive[head_idx])
    corrected_estimate = float(corrected_betas[head_idx])
    corrected_se = float(se_betas_corrected[head_idx])
    correction_factor = (
        naive_estimate / corrected_estimate
        if abs(corrected_estimate) > 1e-12
        else float("nan")
    )

    # Detail frame: per-class corrected contrasts.
    detail = pd.DataFrame(
        {
            "class": [classes[k] for k in range(1, K)],
            "naive_estimate": naive_betas,
            "naive_se": se_betas_naive,
            "corrected_estimate": corrected_betas,
            "corrected_se": se_betas_corrected,
        }
    )
    detail["t"] = detail["corrected_estimate"] / detail["corrected_se"]
    z = sp_stats.norm.ppf(1 - alpha / 2)
    detail["ci_low"] = detail["corrected_estimate"] - z * detail["corrected_se"]
    detail["ci_high"] = detail["corrected_estimate"] + z * detail["corrected_se"]
    detail["pvalue"] = 2 * sp_stats.norm.sf(np.abs(detail["t"]))

    # Inflation factor (delta method on M).  For multi-class we only
    # report a coarse upper-bound version: treat each off-diagonal
    # M[i, j] as an independent multinomial estimate with variance
    # M[i,j](1-M[i,j])/(pi[i] * n_val), and use the Frobenius norm of
    # ∂θ_true/∂vec(M) as a scalar inflation. This is a heuristic — for
    # honest CIs use bootstrap=True.
    n_val = len(val)
    var_M_entries = M * (1.0 - M) / np.maximum(pi[:, None] * n_val, 1.0)
    # Squared sensitivity ‖∂θ_true,head / ∂M‖_F^2 via finite differ.
    head_row = head_idx + 1
    eps = 1e-4
    sens_sq = 0.0
    for i in range(K):
        for j in range(K):
            if M[i, j] == 0 and (i != j):
                continue
            M_pert = M.copy()
            # Perturb M[i, j] keeping row i a probability vector by
            # subtracting eps from M[i, i] (or another non-zero entry
            # in the same row when i == j).
            offset_target = i if i != j else (j + 1) % K
            M_pert[i, j] += eps
            M_pert[i, offset_target] -= eps
            try:
                Q_p = _bayes_posterior(M_pert, pi)
                T_p = _coef_transform(Q_p)
                T_p_inv = np.linalg.inv(T_p)
                theta_p = T_p_inv @ theta_obs
                d = (theta_p[head_row] - theta_true[head_row]) / eps
            except np.linalg.LinAlgError:
                d = 0.0
            sens_sq += (d**2) * var_M_entries[i, j]
    base_var = corrected_se**2
    if base_var > 0 and np.isfinite(sens_sq) and sens_sq >= 0:
        infl = float(np.sqrt(1.0 + sens_sq / base_var))
    else:
        infl = float("nan")

    diag: Dict[str, Any] = {
        "confusion_matrix": M.tolist(),
        "classes": [
            int(c) if isinstance(c, (np.integer, int)) else c for c in classes.tolist()
        ],
        "n_classes": int(K),
        "pi_validation": pi.tolist(),
        "q_posterior": Q.tolist(),
        "transform_matrix": T.tolist(),
        "condition_number": float(sv.max() / max(sv.min(), 1e-300)),
        "agreement": float((val["T_human"].values == val["T_llm"].values).mean()),
        "n_validation": int(len(val)),
        "n_full": int(n),
        "correction_factor": float(correction_factor),
        "se_inflation_factor": infl,
        "se_correction": "first_order",
        "headline_contrast": (f"class={classes[head_idx + 1]} vs ref={classes[0]}"),
    }

    return {
        "estimate": corrected_estimate,
        "se": corrected_se,
        "naive_estimate": naive_estimate,
        "naive_se": se_naive,
        "correction_factor": float(correction_factor),
        "diag": diag,
        "detail": detail,
    }


# ----------------------------------------------------------------------
# Continuous correction (regression calibration / reliability ratio)
# ----------------------------------------------------------------------


def _correct_continuous(
    use_full: pd.DataFrame,
    val: pd.DataFrame,
    cov_cols: List[str],
    alpha: float,
    vce: str = "hc1",
) -> Dict[str, Any]:
    """Continuous-score regression-calibration correction.

    Fits the calibration model ``S_true ~ [1, S_llm, X]`` on the
    validation rows, imputes the calibrated score for every row, and
    re-runs the outcome OLS on the imputed score.  With no covariates
    this reduces exactly to dividing the naive slope by the reliability
    ratio ``λ = Cov(S_llm, S_true) / Var(S_llm)`` (Spearman 1904
    attenuation; Fuller 1987 §1.1; Carroll et al. 2006 ch. 4).
    Returns the same payload dict shape as the discrete paths.
    """
    n = len(use_full)
    s_llm_val = val["T_llm"].astype(np.float64).values
    s_true_val = val["T_human"].astype(np.float64).values

    var_llm = float(np.var(s_llm_val, ddof=1)) if len(val) > 1 else 0.0
    if not np.isfinite(var_llm) or var_llm <= 1e-12:
        raise NumericalInstability(
            "Validation-set LLM scores are (numerically) constant; the "
            "reliability ratio Var-denominator is zero, so the "
            "calibration slope is not estimable."
        )

    # Calibration model on the validation rows: S_true ~ [1, S_llm, X].
    n_val = len(val)
    cov_val = (
        val[cov_cols].astype(np.float64).values if cov_cols else np.zeros((n_val, 0))
    )
    X_cal = np.hstack([np.ones((n_val, 1)), s_llm_val[:, None], cov_val])
    if n_val <= X_cal.shape[1]:
        from ..exceptions import DataInsufficient

        raise DataInsufficient(
            f"Continuous calibration needs more validation rows "
            f"({n_val}) than calibration parameters ({X_cal.shape[1]})."
        )
    gamma, cov_gamma = _ols_hc1(X_cal, s_true_val, vce=vce)
    gamma1 = float(gamma[1])
    var_gamma1 = float(max(cov_gamma[1, 1], 0.0))

    # Simple (unconditional) reliability ratio — reported for
    # interpretability; equals gamma1 when there are no covariates.
    reliability = float(np.cov(s_llm_val, s_true_val, ddof=1)[0, 1] / var_llm)
    if gamma1 <= 0:
        from ..exceptions import IdentificationFailure

        raise IdentificationFailure(
            f"Calibration slope on the validation set is "
            f"{gamma1:.4f} <= 0: the LLM score carries no (positive) "
            "information about the true score, so the attenuation "
            "correction is not identified. Re-prompt the annotator or "
            "enlarge the human-audited sample."
        )

    cal_fitted = X_cal @ gamma
    ss_res = float(np.sum((s_true_val - cal_fitted) ** 2))
    ss_tot = float(np.sum((s_true_val - s_true_val.mean()) ** 2))
    calibration_r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    # Naive OLS: y ~ [1, S_llm, X] on the full sample.
    cov_full = (
        use_full[cov_cols].astype(np.float64).values if cov_cols else np.zeros((n, 0))
    )
    s_llm_full = use_full["T_llm"].astype(np.float64).values
    y_full = use_full["y"].astype(np.float64).values
    X_naive = np.hstack([np.ones((n, 1)), s_llm_full[:, None], cov_full])
    beta_naive, cov_naive = _ols_hc1(X_naive, y_full, vce=vce)
    naive_estimate = float(beta_naive[1])
    se_naive = float(np.sqrt(max(cov_naive[1, 1], 0.0)))

    # Regression calibration: outcome OLS on the imputed score.
    s_hat_full = np.hstack([np.ones((n, 1)), s_llm_full[:, None], cov_full]) @ gamma
    X_rc = np.hstack([np.ones((n, 1)), s_hat_full[:, None], cov_full])
    beta_rc, cov_rc = _ols_hc1(X_rc, y_full, vce=vce)
    corrected_estimate = float(beta_rc[1])
    corrected_se = float(np.sqrt(max(cov_rc[1, 1], 0.0)))

    correction_factor = (
        naive_estimate / corrected_estimate
        if abs(corrected_estimate) > 1e-12
        else float("nan")
    )

    # Validation-set inflation (delta method on gamma1):
    # Var(β̂) ≈ Var_first_order + β̂² · Var(γ̂1) / γ1².
    extra_var = (corrected_estimate**2) * var_gamma1 / (gamma1**2)
    base_var = corrected_se**2
    if base_var > 0:
        infl = float(np.sqrt(1.0 + extra_var / base_var))
    else:
        infl = float("nan")

    diag: Dict[str, Any] = {
        "annotation_type": "continuous",
        "reliability": reliability,
        "calibration_slope": gamma1,
        "calibration_slope_se": float(np.sqrt(var_gamma1)),
        "calibration_r2": calibration_r2,
        "correction_factor": float(correction_factor),
        "n_validation": int(n_val),
        "n_full": int(n),
        "n_classes": None,
        "se_inflation_factor": infl,
        "se_correction": "first_order",
    }
    return {
        "estimate": corrected_estimate,
        "se": corrected_se,
        "naive_estimate": naive_estimate,
        "naive_se": se_naive,
        "correction_factor": float(correction_factor),
        "diag": diag,
        "detail": None,
    }


def _looks_continuous(values: np.ndarray) -> bool:
    """Heuristic: annotation values are continuous scores rather than
    class labels — any non-integer value, or more than 10 distinct
    values."""
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return False
    if np.any(np.abs(finite - np.round(finite)) > 1e-9):
        return True
    return len(np.unique(finite)) > 10


# ----------------------------------------------------------------------
# Bootstrap (joint resampling of validation + unlabeled rows)
# ----------------------------------------------------------------------


def _run_pipeline(
    use_full: pd.DataFrame,
    cov_cols: List[str],
    classes: np.ndarray,
    n_classes: int,
    alpha: float,
    mode: str = "discrete",
) -> Optional[float]:
    """Re-execute the entire correction pipeline on a (resampled)
    full-sample DataFrame.  Returns the headline estimate, or ``None``
    if the resample is degenerate (e.g. a class missing from the
    validation set).  Used by the bootstrap loop.
    """
    val = use_full.dropna(subset=["T_human"])
    if len(val) < 2:
        return None
    try:
        if mode == "continuous":
            payload = _correct_continuous(
                use_full,
                val,
                cov_cols,
                alpha,
            )
        elif n_classes == 2:
            payload = _correct_binary(
                use_full,
                val,
                cov_cols,
                alpha,
            )
        else:
            payload = _correct_multiclass(
                use_full,
                val,
                cov_cols,
                classes,
                alpha,
            )
    except Exception as exc:
        from ..core._fallback import warn_fallback

        warn_fallback(
            "measurement-error correction of the LLM-annotated treatment",
            exc,
            "the corrected estimate is omitted",
        )
        return None
    return float(payload["estimate"])


def _bootstrap_ci(
    use_full: pd.DataFrame,
    cov_cols: List[str],
    classes: np.ndarray,
    n_classes: int,
    alpha: float,
    point: float,
    n_bootstrap: int,
    seed: Optional[int],
    mode: str = "discrete",
) -> Tuple[float, float, float, np.ndarray, int]:
    """Joint resample the full sample and re-run the pipeline; report
    bias-corrected percentile bootstrap CIs.

    Returns ``(se_boot, ci_low, ci_high, draws, n_failed)``.
    """
    rng = np.random.default_rng(seed)
    n = len(use_full)
    arr_full = use_full.reset_index(drop=True)
    draws = np.empty(n_bootstrap)
    n_failed = 0
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        boot_df = arr_full.iloc[idx].reset_index(drop=True)
        est = _run_pipeline(
            boot_df,
            cov_cols,
            classes,
            n_classes,
            alpha,
            mode=mode,
        )
        if est is None or not np.isfinite(est):
            draws[b] = np.nan
            n_failed += 1
        else:
            draws[b] = est
    valid = draws[~np.isnan(draws)]
    if len(valid) < max(50, n_bootstrap // 4):
        from ..exceptions import DataInsufficient

        raise DataInsufficient(
            f"Bootstrap produced only {len(valid)} valid draws out of "
            f"{n_bootstrap}; correction is too unstable for resampling."
        )
    se_boot = float(np.std(valid, ddof=1))
    # Bias-corrected percentile bootstrap (Efron & Tibshirani 1993, §14).
    p0 = float((valid < point).mean())
    p0 = min(max(p0, 1.0 / (len(valid) + 1)), 1.0 - 1.0 / (len(valid) + 1))
    z0 = sp_stats.norm.ppf(p0)
    z_a = sp_stats.norm.ppf(alpha / 2)
    z_b = sp_stats.norm.ppf(1 - alpha / 2)
    a_lo = sp_stats.norm.cdf(2 * z0 + z_a)
    a_hi = sp_stats.norm.cdf(2 * z0 + z_b)
    ci_lo = float(np.quantile(valid, a_lo))
    ci_hi = float(np.quantile(valid, a_hi))
    return se_boot, ci_lo, ci_hi, valid, n_failed


# ----------------------------------------------------------------------
# Public entry point
# ----------------------------------------------------------------------


@records_call("llm_annotator_correct")
@accepts_aliases(y="outcome")
def llm_annotator_correct(
    *,
    annotations_llm: pd.Series,
    outcome: pd.Series,
    annotations_human: Optional[pd.Series] = None,
    covariates: Optional[pd.DataFrame] = None,
    method: str = "auto",
    bootstrap: bool = False,
    n_bootstrap: int = 500,
    bootstrap_seed: Optional[int] = None,
    alpha: float = 0.05,
    vce: str = "hc1",
) -> LLMAnnotatorResult:
    """Correct an OLS coefficient for noise in an LLM-labelled regressor.

    This is regression calibration on a human-validated subset. It is not
    design-based supervised learning (DSL; Egami et al. 2023), which uses
    the known probability of human coding and allows the LLM's errors to
    depend on the outcome. Here the errors must be unrelated to the outcome
    given the true label, and the validated rows must be representative of
    the full sample. If either fails the corrected coefficient is biased.

    Three correction paths share the same API:

    * **Binary T** — ``β_corrected = β_obs / λ`` with
      ``λ = P(T_true=1 | T_obs=1) - P(T_true=1 | T_obs=0)`` estimated on
      the validation rows, or by the partial slope of the human label
      on the LLM label when there are covariates.
    * **Multi-class T** (``K ≥ 3``) — inverse-confusion-matrix
      correction.  The treatment is dummy-encoded with the smallest
      label as reference; per-class contrasts are recovered via a
      linear transformation built from the validation-set Bayes
      posterior ``Q[i, j] = P(T_true=i | T_obs=j)``.
    * **Continuous score** — regression calibration.  The calibration
      model ``S_true ~ S_llm + X`` is fitted on the human-audited
      rows, the calibrated score is imputed for every row, and the
      outcome OLS is re-run on the imputed score.  With no covariates
      this is exactly the classical reliability-ratio correction
      ``β_corrected = β_obs / λ`` with
      ``λ = Cov(S_llm, S_true) / Var(S_llm)``.

    Parameters
    ----------
    annotations_llm : pd.Series
        LLM-derived annotation for every row.  Binary / multi-class
        (numeric class labels) or a continuous score (e.g. sentiment
        in ``[-1, 1]``).
    outcome : pd.Series
        Outcome variable.
    annotations_human : pd.Series, optional
        Human annotation; ``NaN`` where unavailable.  At least 30 rows
        with both LLM and human labels are required; for discrete
        paths every true class must appear at least once.
    covariates : pd.DataFrame, optional
        Additional control variables for the OLS regression. A column that
        the others reproduce is left out with a warning.
    method : {'auto', 'hausman', 'reliability'}, default 'auto'
        Correction method.  ``'auto'`` routes integer-like labels with
        few distinct values to the discrete Hausman / confusion-matrix
        path and anything else to the continuous regression-calibration
        path.  ``'hausman'`` (a historical name, see the module
        docstring) forces the discrete path; ``'reliability'``
        forces the continuous path.
    bootstrap : bool, default False
        If True, run a bias-corrected percentile bootstrap that
        resamples the full sample (validation rows + unlabeled rows
        jointly) ``n_bootstrap`` times.  CIs / SE on the result reflect
        validation-set sampling uncertainty; the first-order versions
        ship in ``model_info['first_order_se']`` and
        ``['first_order_ci']``.
    n_bootstrap : int, default 500
        Bootstrap replicates.
    bootstrap_seed : int, optional
        Seed for the bootstrap RNG (NumPy ``default_rng``).
    alpha : float, default 0.05
        CI level (1 - alpha confidence).
    vce : {'hc1', 'classical'}, default 'hc1'
        Variance of the outcome and calibration regressions.
        ``'classical'`` assumes constant error variances, as R ``mecor``
        does, and reproduces its delta-method standard error.

    Returns
    -------
    LLMAnnotatorResult

    Examples
    --------
    >>> import statspai as sp, pandas as pd, numpy as np
    >>> n, n_val = 1000, 100
    >>> rng = np.random.default_rng(0)
    >>> T_true = (rng.random(n) > 0.5).astype(int)
    >>> noise = (rng.random(n) < 0.15).astype(int)
    >>> T_llm = (T_true ^ noise).astype(int)            # 15% misclass.
    >>> y = 1.0 * T_true + rng.standard_normal(n)        # true ATE 1.0
    >>> human = pd.Series([T_true[i] if i < n_val else np.nan
    ...                    for i in range(n)])
    >>> r = sp.llm_annotator_correct(
    ...     annotations_llm=pd.Series(T_llm),
    ...     annotations_human=human,
    ...     outcome=pd.Series(y),
    ... )
    >>> isinstance(r, sp.LLMAnnotatorResult)
    True
    >>> bool(0.7 < r.estimate < 1.3)    # corrected toward the true ATE 1.0
    True

    Continuous AI scores (e.g. LLM sentiment) with a human-audited
    subsample use the regression-calibration path automatically:

    >>> s_true = rng.uniform(-1, 1, n)
    >>> s_ai = np.clip(s_true + rng.normal(0, 0.5, n), -1, 1)
    >>> sales = 100 + 30 * s_true + rng.normal(0, 6, n)
    >>> human_s = pd.Series([s_true[i] if i < n_val else np.nan
    ...                      for i in range(n)])
    >>> rc = sp.llm_annotator_correct(
    ...     annotations_llm=pd.Series(s_ai),
    ...     annotations_human=human_s,
    ...     outcome=pd.Series(sales),
    ... )
    >>> rc.estimand
    'slope'
    >>> bool(abs(rc.estimate - 30) < abs(rc.naive_estimate - 30))
    True

    Notes
    -----
    The small-sample factor of the HC1 variances is ``n / (n - rank)``.

    .. versionchanged:: 1.61.0
        The factor counted the columns of the design, so redundant
        covariates (a full set of dummies, a duplicate) inflated every
        standard error. A covariate with values near 1e7 or more could also
        change the estimate, because the normal equations were solved with a
        truncated pseudo-inverse. Both are corrected.

    References
    ----------
    Related work, not implemented here: Egami, Hinck, Stewart & Wei
    (NeurIPS 2023), arXiv:2306.04746. [@egami2023imperfect]
    Hausman, Abrevaya & Scott-Morton (J. Econometrics 1998).
    [@hausman1998misclassification]
    Fuller (1987), *Measurement Error Models*, Wiley —
    doi:10.1002/9780470316665. [@fuller1987measurement]
    Carroll, Ruppert, Stefanski & Crainiceanu (2006), *Measurement
    Error in Nonlinear Models* (2nd ed.), Chapman & Hall/CRC —
    doi:10.1201/9781420010138. [@carroll2006measurement]
    """
    if method not in {"auto", "hausman", "reliability"}:
        raise ValueError(
            f"Unknown method={method!r}. Supported: 'auto', 'hausman', "
            "'reliability'."
        )
    if vce not in {"hc1", "classical"}:
        raise MethodIncompatibility(
            f"Unknown vce={vce!r}. Supported: 'hc1', 'classical'.",
            recovery_hint="Pass vce='hc1' or vce='classical'.",
        )
    _validate_inputs(
        annotations_llm,
        annotations_human,
        outcome,
        covariates,
    )
    use_full, val, cov_cols = _build_frames(
        annotations_llm,
        annotations_human,
        outcome,
        covariates,
    )

    all_labels = np.concatenate(
        [
            use_full["T_llm"].astype(np.float64).values,
            val["T_human"].astype(np.float64).values,
        ]
    )
    if method == "reliability":
        continuous = True
    elif method == "hausman":
        if _looks_continuous(all_labels):
            raise ValueError(
                "method='hausman' requires discrete class labels, but the "
                "annotations look continuous (non-integer values or more "
                "than 10 distinct levels). Use method='reliability' (or "
                "the default method='auto') for continuous scores."
            )
        continuous = False
    else:
        continuous = _looks_continuous(all_labels)

    if continuous:
        classes_all = np.array([])
        n_classes = 0
        payload = _correct_continuous(use_full, val, cov_cols, alpha, vce)
    else:
        # Determine class set from the union of LLM and human labels.
        classes_llm = pd.Series(use_full["T_llm"]).dropna().unique()
        classes_h = pd.Series(val["T_human"]).dropna().unique()
        classes_all = np.unique(np.concatenate([classes_llm, classes_h]))
        classes_all = np.sort(classes_all)
        n_classes = len(classes_all)
        if n_classes < 2:
            from ..exceptions import DataInsufficient

            raise DataInsufficient(
                f"Need at least 2 distinct classes in (T_llm ∪ T_human); "
                f"got {n_classes}."
            )

        if n_classes == 2:
            payload = _correct_binary(use_full, val, cov_cols, alpha, vce)
        else:
            payload = _correct_multiclass(
                use_full,
                val,
                cov_cols,
                classes_all,
                alpha,
                vce,
            )

    point = float(payload["estimate"])
    first_order_se = float(payload["se"])
    z = sp_stats.norm.ppf(1 - alpha / 2)
    fo_ci_lo = point - z * first_order_se
    fo_ci_hi = point + z * first_order_se

    resolved_method = "reliability" if continuous else "hausman"
    diag = dict(payload["diag"])
    diag["method"] = resolved_method
    diag["vce"] = vce
    diag["method_family"] = (
        "regression-calibration (Fuller 1987; Carroll et al. 2006)"
        if continuous
        else "regression-calibration (misclassified regressor, validated subset)"
    )
    diag["first_order_se"] = first_order_se
    diag["first_order_ci"] = (float(fo_ci_lo), float(fo_ci_hi))

    if bootstrap:
        if n_bootstrap < 50:
            raise ValueError(
                f"n_bootstrap={n_bootstrap} is too small; require >= 50 "
                "for stable bias correction."
            )
        se_b, lo_b, hi_b, draws, n_failed = _bootstrap_ci(
            use_full,
            cov_cols,
            classes_all,
            n_classes,
            alpha,
            point=point,
            n_bootstrap=n_bootstrap,
            seed=bootstrap_seed,
            mode="continuous" if continuous else "discrete",
        )
        report_se = se_b
        ci_lo, ci_hi = lo_b, hi_b
        diag["bootstrap"] = {
            "n_bootstrap": int(n_bootstrap),
            "n_valid": int(len(draws)),
            "n_failed": int(n_failed),
            "seed": bootstrap_seed,
            "method": "bias_corrected_percentile",
            "se": float(se_b),
            "ci": (float(lo_b), float(hi_b)),
            "mean": float(np.mean(draws)),
            "median": float(np.median(draws)),
        }
        diag["se_correction"] = "bias_corrected_bootstrap"
    else:
        infl = diag.get("se_inflation_factor")
        if infl is not None and np.isfinite(infl) and infl >= 1.0:
            report_se = first_order_se * float(infl)
            diag["se_correction"] = "delta_method"
        else:
            report_se = first_order_se
        ci_lo, ci_hi = point - z * report_se, point + z * report_se

    if report_se > 0:
        pval = float(2 * sp_stats.norm.sf(abs(point / report_se)))
    else:
        pval = float("nan")

    diag["status"] = "experimental"

    if continuous:
        estimand = "slope"
    elif n_classes == 2:
        estimand = "ATE"
    else:
        estimand = "ATE_first_contrast"
    return LLMAnnotatorResult(
        method="llm_annotator_correct",
        estimand=estimand,
        estimate=point,
        se=float(report_se),
        pvalue=pval,
        ci=(float(ci_lo), float(ci_hi)),
        alpha=alpha,
        n_obs=int(payload["diag"]["n_full"]),
        naive_estimate=payload["naive_estimate"],
        naive_se=payload["naive_se"],
        correction_factor=payload["correction_factor"],
        annotator_diagnostics=diag,
        detail=payload["detail"],
    )
