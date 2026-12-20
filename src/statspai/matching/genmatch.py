"""
Genetic Matching (Diamond & Sekhon 2013).

The generalised distance is

.. math::

    d_W(x_i, x_j) = (x_i - x_j)^\\top S_d^{-1/2}\\, W\\, S_d^{-1/2} (x_i - x_j),

where :math:`S_d` is the **diagonal** matrix of full-sample covariate
variances and :math:`W` is a diagonal weight matrix found by a genetic
(evolutionary) search that maximises the *minimum* across-covariate
balance p-value (Kolmogorov-Smirnov + t-tests, following the `Matching`
R package).

:math:`S_d` is diagonal, not the full covariance: that is the metric
``Matching::Match(Weight = 3, Weight.matrix = W)`` implements, and it is
verified pair-for-pair against that function in
``tests/reference_parity/test_matching_r_parity.py``. The genetic search
itself is stochastic and is not reproducible across languages, so what is
pinned is the deterministic matching kernel given a supplied ``W``.

Outputs
-------
* the optimal weight vector,
* matched treated-control pair indices,
* a ``balance`` table of standardised mean differences pre/post match,
* the ATT estimate + its matched-pair standard error (see the warning
  under :class:`GenMatchResult` — it is *not* a bootstrap).

References
----------
Diamond, A. & Sekhon, J. S. (2013).
"Genetic matching for estimating causal effects." *Review of Economics
and Statistics*, 95(3), 932-945. [@diamond2013genetic]
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from .._aliases import accepts_aliases
from .._result_serialize import ResultProtocolMixin
from ..core._covariates import expands_categorical_covariates as _expands_categorical


@dataclass
class GenMatchResult(ResultProtocolMixin):
    """Output of :func:`sp.genmatch` (Diamond-Sekhon genetic matching).

    Holds the ATT estimate and its standard error, the optimal covariate
    weight vector, the matched control indices, and a pre/post balance
    table. Call ``.summary()`` for a formatted report.

    .. warning::

       ``att_se`` is the **matched-pair** standard error
       ``sd(Y_t - Y_c) / sqrt(n_pairs)``, *not* a bootstrap — earlier
       versions of this docstring said "bootstrap SE", which was never what
       the code computed. It conditions on the realised match structure and
       on the fitted covariate weights, and genetic matching matches **with
       replacement** (on a typical run one control serves a dozen treated
       units), so it ignores exactly the dependence that makes this
       estimator's naive SE too small.

       The same formula, measured on ``sp.match`` over 36 designs x 1000
       replications (``benchmarks/matching_se_coverage.py``), runs
       0.56-0.91x the true sampling SD and never reaches nominal coverage
       (0.71-0.92 against a nominal 0.95). Treat ``att_se`` as a lower
       bound; for inference that covers, bootstrap the whole pipeline or
       use ``sp.match(se_method='abadie_imbens')``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> n = 300
    >>> x1 = rng.normal(size=n)
    >>> x2 = rng.normal(size=n)
    >>> p = 1.0 / (1.0 + np.exp(-(0.5 * x1 - 0.5 * x2 - 0.5)))
    >>> d = rng.binomial(1, p)
    >>> y = 1.0 + 2.0 * d + x1 + x2 + rng.normal(size=n)
    >>> df = pd.DataFrame({'y': y, 'd': d, 'x1': x1, 'x2': x2})
    >>> res = sp.genmatch(df, y='y', treat='d', covariates=['x1', 'x2'],
    ...                   population_size=10, generations=5)
    >>> isinstance(res, sp.GenMatchResult)
    True
    >>> res.n_treated
    111
    """

    _citation_keys = ("diamond2013genetic",)

    att: float
    att_se: float
    ci: tuple
    pvalue: float
    weights: np.ndarray
    balance: pd.DataFrame
    matches: np.ndarray  # (n_treated, k) indices of matched controls
    n_treated: int
    n_obs: int
    detail: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:  # pragma: no cover
        return (
            "Genetic Matching (Diamond-Sekhon 2013)\n"
            "--------------------------------------\n"
            f"  n_treated : {self.n_treated}\n"
            f"  ATT       : {self.att:.4f}  (SE={self.att_se:.4f})\n"
            f"  CI        : [{self.ci[0]:.4f}, {self.ci[1]:.4f}]\n"
            f"  p-value   : {self.pvalue:.4f}\n"
            "Balance summary:\n"
            f"{self.balance.to_string(index=False)}"
        )

    def __repr__(self) -> str:  # pragma: no cover
        return f"GenMatchResult(ATT={self.att:.4f}, n_treated={self.n_treated})"


def _standardised_diff(x_t: np.ndarray, x_c: np.ndarray) -> float:
    gap = float(x_t.mean() - x_c.mean())
    pooled = float(np.sqrt(0.5 * (np.var(x_t, ddof=1) + np.var(x_c, ddof=1))))
    rounding = 1e-12 * max(float(np.abs(x_t).max()), float(np.abs(x_c).max()))
    if pooled <= rounding:
        # no spread in either group: no gap, or an infinite one
        return 0.0 if abs(gap) <= rounding else float(np.sign(gap) * np.inf)
    return gap / pooled


def _ks_p(x_t: np.ndarray, x_c: np.ndarray, failures: Optional[list] = None) -> float:
    try:
        return float(stats.ks_2samp(x_t, x_c).pvalue)
    except Exception as exc:
        from ..exceptions import StatsPAIWarning
        from ..exceptions import warn as _sp_warn

        _sp_warn(
            StatsPAIWarning,
            "genmatch: KS balance test failed (degenerate sample; "
            f"{type(exc).__name__}); reporting p=1.0 for this covariate.",
            stacklevel=2,
        )
        if failures is not None:
            failures.append(type(exc).__name__)
        return 1.0


def _match_with_weights(
    X_t: np.ndarray, X_c: np.ndarray, w: np.ndarray, k_nn: int = 1
) -> np.ndarray:
    """k-NN match under ``d = D' S_d^{-1/2} W S_d^{-1/2} D``.

    ``S_d`` is the diagonal matrix of *full-sample* covariate variances
    (denominator ``n-1``). That is the metric ``Matching::Match(Weight = 3,
    Weight.matrix = W)`` uses, verified pair-for-pair against it; scaling by
    the control group's variances instead (as this did before v1.21)
    silently changes which controls are selected.
    """
    X_all = np.vstack([X_t, X_c])
    mu = X_all.mean(axis=0, keepdims=True)
    sd = X_all.std(axis=0, ddof=1, keepdims=True)
    sd = np.where(sd > 1e-12 * np.abs(X_all).max(axis=0, keepdims=True), sd, 1.0)
    Xt = (X_t - mu) / sd
    Xc = (X_c - mu) / sd
    W = np.sqrt(np.clip(w, 0, None))
    Xt_w = Xt * W
    Xc_w = Xc * W
    # Compute distances (n_t x n_c)
    dists = np.sum((Xt_w[:, None, :] - Xc_w[None, :, :]) ** 2, axis=2)
    k_nn = min(k_nn, Xc.shape[0])
    return np.argpartition(dists, kth=k_nn - 1, axis=1)[:, :k_nn]


def _balance_stats(
    X_t: np.ndarray,
    X_c: np.ndarray,
    matches: np.ndarray,
    names: Sequence[str],
    failures: Optional[list] = None,
) -> pd.DataFrame:
    rows = []
    for j, name in enumerate(names):
        smd_pre = _standardised_diff(X_t[:, j], X_c[:, j])
        matched_c = X_c[matches.flatten(), j]
        matched_t = np.repeat(X_t[:, j], matches.shape[1])
        smd_post = _standardised_diff(matched_t, matched_c)
        ks_pre = _ks_p(X_t[:, j], X_c[:, j], failures=failures)
        ks_post = _ks_p(X_t[:, j], matched_c, failures=failures)
        rows.append(
            {
                "variable": name,
                "smd_pre": smd_pre,
                "smd_post": smd_post,
                "ks_p_pre": ks_pre,
                "ks_p_post": ks_post,
            }
        )
    return pd.DataFrame(rows)


def _fitness(
    X_t: np.ndarray, X_c: np.ndarray, w: np.ndarray, k_nn: int, names: Sequence[str]
) -> float:
    matches = _match_with_weights(X_t, X_c, w, k_nn=k_nn)
    bal = _balance_stats(X_t, X_c, matches, names)
    # worst p-value across covariates; higher = better balance
    worst = float(min(bal["ks_p_post"].min(), 1.0))
    max_smd = float(np.max(np.abs(bal["smd_post"])))
    # maximise min p-value while penalising large SMD
    return worst - 0.1 * max_smd


@accepts_aliases(seed="random_state")
@_expands_categorical("covariates")
def genmatch(
    data: pd.DataFrame,
    y: str,
    treat: str,
    covariates: Sequence[str],
    k: int = 1,
    population_size: int = 40,
    generations: int = 20,
    mutation_rate: float = 0.2,
    alpha: float = 0.05,
    random_state: int = 42,
) -> GenMatchResult:
    """
    Genetic Matching for ATT estimation.

    Parameters
    ----------
    data : pd.DataFrame
    y : str
    treat : str
        Binary treatment indicator.
    covariates : sequence of str
    k : int, default 1
        Number of matches per treated unit.
    population_size : int, default 40
    generations : int, default 20
    mutation_rate : float, default 0.2
    alpha : float, default 0.05
    random_state : int, default 42

    Returns
    -------
    GenMatchResult

    Notes
    -----
    Degenerate Kolmogorov-Smirnov balance tests fall back to p=1.0 with
    a ``StatsPAIWarning``; failures in the final balance table are
    counted in ``result.detail['ks_test_failures']``.

    .. versionchanged:: 1.61.0
        The fixed 1e-12 added to every variance is gone; it moved the
        standardised differences of a covariate with a standard deviation below
        1e-3.

    Examples
    --------
    Simulated observational data with two confounders (true ATT = 2):

    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> n = 300
    >>> x1 = rng.normal(size=n)
    >>> x2 = rng.normal(size=n)
    >>> p = 1.0 / (1.0 + np.exp(-(0.5 * x1 - 0.5 * x2 - 0.5)))
    >>> d = rng.binomial(1, p)
    >>> y = 1.0 + 2.0 * d + x1 + x2 + rng.normal(size=n)
    >>> df = pd.DataFrame({'y': y, 'd': d, 'x1': x1, 'x2': x2})

    Small genetic-search settings keep the example fast; prefer the
    defaults (``population_size=40``, ``generations=20``) in practice:

    >>> res = sp.genmatch(df, y='y', treat='d',
    ...                   covariates=['x1', 'x2'],
    ...                   population_size=10, generations=5)
    >>> res.n_treated
    111
    >>> round(res.att, 2)
    1.73
    >>> res.balance.columns.tolist()
    ['variable', 'smd_pre', 'smd_post', 'ks_p_pre', 'ks_p_post']
    """
    cov = list(covariates)
    df = data[[y, treat] + cov].dropna().reset_index(drop=True)
    Y = df[y].to_numpy(dtype=float)
    D = df[treat].to_numpy(dtype=int)
    X = df[cov].to_numpy(dtype=float)
    idx_t = np.where(D == 1)[0]
    idx_c = np.where(D == 0)[0]
    X_t = X[idx_t]
    X_c = X[idx_c]

    p = len(cov)
    rng = np.random.default_rng(random_state)

    # Initial population: uniform random in [0.1, 10]
    population = rng.uniform(0.1, 10.0, size=(population_size, p))
    fitness = np.array([_fitness(X_t, X_c, w, k, cov) for w in population])
    for gen in range(generations):
        # rank-based selection
        order = np.argsort(fitness)[::-1]
        parents = population[order[: population_size // 2]]
        # breed
        children = []
        for _ in range(population_size - len(parents)):
            a, b = rng.integers(0, len(parents), size=2)
            mix = rng.uniform(size=p)
            child = mix * parents[a] + (1 - mix) * parents[b]
            # mutate
            if rng.random() < mutation_rate:
                idx_mut = rng.integers(0, p)
                child[idx_mut] *= rng.uniform(0.5, 2.0)
            children.append(child)
        children_arr = np.asarray(children)
        population = np.vstack([parents, children_arr])
        fitness = np.array([_fitness(X_t, X_c, w, k, cov) for w in population])

    best = population[np.argmax(fitness)]
    matches = _match_with_weights(X_t, X_c, best, k_nn=k)
    ks_failures: list = []
    balance = _balance_stats(X_t, X_c, matches, cov, failures=ks_failures)

    # ATT estimation
    Y_t = Y[idx_t]
    Y_c_match = Y[idx_c[matches]].mean(axis=1)
    att = float(np.mean(Y_t - Y_c_match))
    # Matched-pair standard error: sd(Y_t - Y_c) / sqrt(n_pairs). This is
    # NOT the Abadie-Imbens variance (which adds the reused-control term),
    # and it is not a bootstrap. It conditions on both the realised match
    # structure and the fitted covariate weights, and genetic matching
    # matches with replacement, so it is anti-conservative -- see the
    # warning on GenMatchResult for the measured coverage.
    diffs = Y_t - Y_c_match
    att_se = float(np.std(diffs, ddof=1) / np.sqrt(len(diffs)))

    n_reused = int(len(matches.ravel()) - len(np.unique(matches)))
    if n_reused > 0:
        warnings.warn(
            f"sp.genmatch: att_se is the matched-pair standard error, not a "
            f"bootstrap. {n_reused} of {len(matches.ravel())} matches reuse "
            "a control, and this formula treats the pairs as independent, so "
            "it is anti-conservative. Measured on the same formula over 36 "
            "designs x 1000 replications "
            "(benchmarks/matching_se_coverage.py) it runs 0.56-0.91x the "
            "true sampling SD, with coverage 0.71-0.92 against a nominal "
            "0.95. Treat it as a lower bound.",
            UserWarning,
            stacklevel=2,
        )
    z = att / att_se if att_se > 0 else 0.0
    pval = float(2 * stats.norm.sf(abs(z)))
    crit = float(stats.norm.ppf(1 - alpha / 2))
    ci = (att - crit * att_se, att + crit * att_se)

    _result = GenMatchResult(
        att=att,
        att_se=att_se,
        ci=ci,
        pvalue=pval,
        weights=best,
        balance=balance,
        matches=matches,
        n_treated=len(idx_t),
        n_obs=len(df),
        detail={
            "fitness": float(fitness.max()),
            "ks_test_failures": len(ks_failures),
        },
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.matching.genmatch",
            params={
                "y": y,
                "treat": treat,
                "covariates": list(covariates),
                "k": k,
                "population_size": population_size,
                "generations": generations,
                "mutation_rate": mutation_rate,
                "alpha": alpha,
                "random_state": random_state,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result


__all__ = ["genmatch", "GenMatchResult"]
