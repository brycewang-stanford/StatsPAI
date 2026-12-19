"""Text-adjusted treatment effects in the spirit of Veitch, Sridhar and Blei.

Estimate the average treatment effect of a (typically binary)
treatment indicator while controlling for the confounding variation
captured in a low-dimensional text embedding.

Approach (simplified MVP):

    1. Embed each document via :func:`statspai.causal_text._common.embed_texts`
       to an ``(n, k)`` real-valued matrix.
    2. Treat the embedding columns as additional confounders.
    3. Estimate the ATE via outcome regression — OLS on the joined
       ``[treatment, embedding, covariates]`` design matrix.  The
       coefficient on ``treatment`` is the ATE.
    4. Compute heteroskedasticity-robust (HC1) standard errors via the
       sandwich formula computed locally (so we don't pull in
       statsmodels for the MVP).

Status: **experimental.**  The article fine-tunes a language model with
propensity and outcome heads (CausalBERT, ``sp.causal_bert`` here).  This
function adjusts linearly for a fixed embedding instead; it is a coarser
approximation that produces an unbiased ATE estimate
under the (strong) assumption that all text-based confounding is
captured by the projection.

References
----------
Veitch, V., Sridhar, D., & Blei, D. M. (2019). "Adapting text embeddings
for causal inference." *UAI*. arXiv:1905.12741.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from .._aliases import accepts_aliases
from .._input_validation import check_columns
from ..core.results import CausalResult
from ..exceptions import NumericalInstability
from ._common import embed_texts

__all__ = ["text_treatment_effect", "TextTreatmentResult"]


class TextTreatmentResult(CausalResult):
    """ATE result for text-as-treatment estimation.

    Subclasses :class:`CausalResult` so it inherits ``.tidy()``,
    ``.to_latex()``, ``.cite()``, and the agent-native ``.to_dict()``
    when P0's additions are present.  Exposes embedding-specific
    metadata on the instance and inside ``model_info['text_diagnostics']``
    so agents can introspect what happened.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> docs = ['good service' if rng.random() > 0.5 else 'late delivery'
    ...         for _ in range(n)]
    >>> treat = rng.binomial(1, 0.5, size=n)
    >>> y = 2.0 * treat + rng.normal(size=n)
    >>> df = pd.DataFrame({'review': docs, 'treat': treat, 'y': y})
    >>> res = sp.text_treatment_effect(
    ...     df, text_col='review', outcome='y', treatment='treat',
    ...     n_components=8, seed=0,
    ... )
    >>> isinstance(res, sp.TextTreatmentResult)
    True
    >>> res.estimand
    'ATE'
    >>> res.embedding_dim
    8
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
        embedding_dim: int,
        embedder_name: str,
        diagnostics: Optional[Dict[str, Any]] = None,
        model_info: Optional[Dict[str, Any]] = None,
    ):
        # Flatten text-specific diagnostics into model_info so they
        # surface via CausalResult's inherited `.diagnostics` property
        # (which returns model_info verbatim). The full block is also
        # kept under `model_info['text_diagnostics']` for callers that
        # want a self-contained sub-dict.
        flat = dict(diagnostics or {})
        flat.update(
            {
                "embedding_dim": int(embedding_dim),
                "embedder_name": str(embedder_name),
                "status": "experimental",
            }
        )
        mi = dict(model_info or {})
        mi.update(flat)
        mi["text_diagnostics"] = dict(flat)
        super().__init__(
            method=method,
            estimand=estimand,
            estimate=estimate,
            se=se,
            pvalue=pvalue,
            ci=ci,
            alpha=alpha,
            n_obs=n_obs,
            model_info=mi,
        )
        self.embedding_dim = int(embedding_dim)
        self.embedder_name = str(embedder_name)

    # Own layout without the base class's digits= / fmt= precision options;
    # passing them raises TypeError rather than being ignored.
    def summary(  # type: ignore[override]
        self,
        alpha: Optional[float] = None,
    ) -> str:  # pragma: no cover (cosmetic)
        lines = [
            "TextTreatmentResult (experimental)",
            "=" * 60,
            f"  Method            : {self.method}",
            f"  Estimand          : {self.estimand}",
            f"  Estimate          : {self.estimate:.4f}",
            f"  SE                : {self.se:.4f}",
            f"  95% CI            : [{self.ci[0]:.4f}, {self.ci[1]:.4f}]",
            f"  p-value           : {self.pvalue:.4f}",
            f"  N obs             : {self.n_obs}",
            f"  Embedding dim     : {self.embedding_dim}",
            f"  Embedder          : {self.embedder_name}",
            "  Status            : experimental",
        ]
        return "\n".join(lines)


@accepts_aliases(treat="treatment", y="outcome")
def text_treatment_effect(
    data: pd.DataFrame,
    *,
    text_col: str,
    outcome: str,
    treatment: str,
    covariates: Optional[List[str]] = None,
    embedder: Union[str, Callable] = "hash",
    n_components: int = 20,
    seed: int = 0,
    alpha: float = 0.05,
) -> TextTreatmentResult:
    """Estimate the ATE of a text-derived treatment via embedding adjustment.

    Parameters
    ----------
    data : pd.DataFrame
    text_col : str
        Column containing the document text (string).
    outcome : str
        Outcome column (numeric).
    treatment : str
        Treatment column (binary or continuous).  This is the variable
        whose coefficient is interpreted as the ATE.
    covariates : list of str, optional
        Additional non-text covariates to include in the adjustment
        regression.
    embedder : {'hash', 'sbert'} or callable, default 'hash'
        Text embedder.  See :func:`statspai.causal_text._common.embed_texts`.
    n_components : int, default 20
        Embedding dimensionality (for 'hash'); ignored for 'sbert'.
    seed : int, default 0
    alpha : float, default 0.05
        CI level (1 - alpha confidence).

    Returns
    -------
    TextTreatmentResult

    Notes
    -----
    The ``'hash'`` embedder drops tokens into ``n_components`` buckets, and
    two tokens that share a bucket cannot be told apart by the adjustment.
    When the confounding runs through such tokens, part of it stays in the
    estimate and the standard error does not account for it. On a design
    with an eight-word vocabulary, a text-borne confounder and a true
    effect of 1.0, 20 buckets gave a mean of 1.08 with 57% coverage of the
    nominal 95% interval; 256 buckets gave 1.02 and every interval
    covered. Raise
    ``n_components`` well above the vocabulary that matters, or pass a
    dense embedder.

    Examples
    --------
    >>> import statspai as sp, numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({
    ...     "text": ["great product love it"] * 15 + ["terrible buggy slow"] * 15,
    ...     "treatment": [1] * 15 + [0] * 15,
    ...     "outcome": list(rng.normal(4.0, 0.3, 15)) + list(rng.normal(2.0, 0.3, 15)),
    ... })
    >>> r = sp.text_treatment_effect(df, text_col="text", outcome="outcome",
    ...                              treatment="treatment", n_components=2)
    >>> r.estimand, r.embedding_dim
    ('ATE', 2)
    >>> bool(np.isfinite(r.estimate) and r.se > 0)
    True
    """
    cov = list(covariates or [])
    check_columns(
        data,
        {
            "text_col": text_col,
            "outcome": outcome,
            "treatment": treatment,
            "covariates": cov,
        },
        function="sp.text_treatment_effect",
    )

    # Drop rows with NaN in any required column.
    use = data[[text_col, outcome, treatment, *cov]].copy()
    use = use.dropna(subset=[outcome, treatment, *cov])
    if len(use) < max(20, n_components + 4):
        from ..exceptions import DataInsufficient

        raise DataInsufficient(
            f"Need at least {max(20, n_components + 4)} non-missing rows "
            f"for n_components={n_components}; got {len(use)}."
        )
    use[text_col] = use[text_col].fillna("")

    # Embed text.
    Z = embed_texts(
        use[text_col].astype(str).values,
        embedder=embedder,
        n_components=n_components,
        seed=seed,
    )
    if Z.shape[1] < 1:
        raise ValueError("Embedder returned 0 components.")
    actual_k = Z.shape[1]

    y = use[outcome].astype(np.float64).values
    t = use[treatment].astype(np.float64).values
    n = len(y)
    cov_mat = use[cov].astype(np.float64).values if cov else np.zeros((n, 0))

    # Build design matrix [intercept, t, cov, Z].
    X = np.hstack(
        [
            np.ones((n, 1)),
            t.reshape(-1, 1),
            cov_mat,
            Z,
        ]
    )
    treat_idx = 1  # column index of `treatment` in X

    # OLS via lstsq.
    XtX = X.T @ X
    try:
        XtX_inv = np.linalg.pinv(XtX)
    except np.linalg.LinAlgError as exc:
        raise NumericalInstability(
            f"OLS normal equations singular: {exc}. "
            "Try lowering n_components or removing collinear covariates."
        ) from exc
    beta = XtX_inv @ (X.T @ y)
    yhat = X @ beta
    resid = y - yhat

    # HC1 sandwich standard errors. The small-sample factor counts the
    # *rank* of the design, not its columns: a hashing embedding with more
    # buckets than the vocabulary fills has all-zero columns, and one-hot
    # style embeddings add up to the intercept. Through 1.60.0 the column
    # count was used, which overstated the standard error by
    # sqrt((n - rank) / (n - columns)) on such designs.
    p = X.shape[1]
    rank = int(np.linalg.matrix_rank(X))
    if rank < p:
        rank_without = int(np.linalg.matrix_rank(np.delete(X, treat_idx, axis=1)))
        if rank_without == rank:
            from ..exceptions import IdentificationFailure

            raise IdentificationFailure(
                "sp.text_treatment_effect: the treatment is an exact linear "
                "combination of the text embedding and the covariates, so "
                "its coefficient is not identified.",
                recovery_hint="Use fewer embedding components or drop the "
                "covariate that reproduces the treatment.",
                diagnostics={"rank": rank, "n_columns": int(p)},
            )
    df_resid = max(n - rank, 1)
    Omega = (X.T * (resid**2)) @ X
    cov_hc1 = (n / df_resid) * (XtX_inv @ Omega @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(cov_hc1), 0.0))

    estimate = float(beta[treat_idx])
    se_t = float(se[treat_idx])
    z = sp_stats.norm.ppf(1 - alpha / 2)
    ci_lo = estimate - z * se_t
    ci_hi = estimate + z * se_t
    pval = float(2 * sp_stats.norm.sf(abs(estimate / se_t)))

    diagnostics: Dict[str, Any] = {
        "n_text_components": int(actual_k),
        "embedder": embedder if isinstance(embedder, str) else "callable",
        "n_obs": int(n),
        "design_rank": int(rank),
        "n_design_columns": int(p),
        "status": "experimental",
        "method_family": "text-as-treatment (linear adjustment for an embedding)",
    }

    _result = TextTreatmentResult(
        method="text_treatment_effect",
        estimand="ATE",
        estimate=estimate,
        se=se_t,
        ci=(float(ci_lo), float(ci_hi)),
        pvalue=pval,
        alpha=alpha,
        n_obs=int(n),
        embedding_dim=int(actual_k),
        embedder_name=embedder if isinstance(embedder, str) else "callable",
        diagnostics=diagnostics,
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.causal_text.text_treatment_effect",
            params={
                "text_col": text_col,
                "outcome": outcome,
                "treatment": treatment,
                "covariates": list(covariates) if covariates else None,
                "embedder": embedder if isinstance(embedder, str) else "callable",
                "n_components": n_components,
                "seed": seed,
                "alpha": alpha,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result
