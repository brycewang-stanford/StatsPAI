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
from typing import Any, Dict, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from .._result_tidy import with_level
from ..core._covariates import expands_categorical_covariates as _expands_categorical
from ..exceptions import MethodIncompatibility

#: Controls this close to the k-th smallest squared distance are tied with it
#: (R ``Matching``'s documented ``distance.tolerance``).
_TIE_TOLERANCE = 1e-5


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
    # (n_treated, k) positions among the controls; with ties="all" the k
    # nearest, the tied ones being in detail["pairs"]
    matches: np.ndarray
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


def _weighted_smd(x_t: np.ndarray, x_c: np.ndarray, w: np.ndarray) -> float:
    """:func:`_standardised_diff` of weighted pairs."""
    total = float(w.sum())

    def moments(x: np.ndarray) -> Tuple[float, float]:
        m = float(w @ x) / total
        return m, float(w @ (x - m) ** 2) / (total - 1.0)

    (mt, vt), (mc, vc) = moments(x_t), moments(x_c)
    pooled = float(np.sqrt(0.5 * (vt + vc)))
    rounding = 1e-12 * max(float(np.abs(x_t).max()), float(np.abs(x_c).max()))
    if pooled <= rounding:
        return 0.0 if abs(mt - mc) <= rounding else float(np.sign(mt - mc) * np.inf)
    return (mt - mc) / pooled


def _weighted_ks_p(x_t: np.ndarray, x_c: np.ndarray, w: np.ndarray, m: int) -> float:
    """Kolmogorov-Smirnov p-value of ``x_t`` against weighted controls, which
    count as ``m`` observations (the approximation of ``ks_2samp``)."""
    grid = np.unique(np.concatenate([x_t, x_c]))
    order = np.argsort(x_c, kind="stable")
    cum = np.concatenate([[0.0], np.cumsum(w[order])]) / w.sum()
    F_c = cum[np.searchsorted(x_c[order], grid, side="right")]
    F_t = np.searchsorted(np.sort(x_t), grid, side="right") / len(x_t)
    gap = float(np.abs(F_t - F_c).max())
    n = max(1, int(round(len(x_t) * m / (len(x_t) + m))))
    return float(np.clip(stats.kstwo.sf(gap, n), 0.0, 1.0))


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


def _weighted_sq_distances(
    X_t: np.ndarray, X_c: np.ndarray, w: np.ndarray
) -> np.ndarray:
    """Squared distances ``d = D' S_d^{-1/2} W S_d^{-1/2} D``, treated x control.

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
    out: np.ndarray = np.sum((Xt_w[:, None, :] - Xc_w[None, :, :]) ** 2, axis=2)
    return out


def _match_with_weights(
    X_t: np.ndarray, X_c: np.ndarray, w: np.ndarray, k_nn: int = 1
) -> np.ndarray:
    """k-NN match under :func:`_weighted_sq_distances`."""
    dists = _weighted_sq_distances(X_t, X_c, w)
    k_nn = min(k_nn, X_c.shape[0])
    return np.argpartition(dists, kth=k_nn - 1, axis=1)[:, :k_nn]


def _matched_pairs(
    X_t: np.ndarray, X_c: np.ndarray, w: np.ndarray, k_nn: int, ties: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(matches, i, j, weight)``: the k nearest controls, and every pair of
    treated ``i`` and control ``j`` used, whose weights sum to 1 within ``i``."""
    if ties == "first":
        matches = _match_with_weights(X_t, X_c, w, k_nn)
        k = matches.shape[1]
        i = np.repeat(np.arange(len(X_t)), k)
        return matches, i, matches.ravel(), np.full(i.size, 1.0 / k)
    d = _weighted_sq_distances(X_t, X_c, w)
    k = min(k_nn, X_c.shape[0])
    matches = np.argsort(d, axis=1, kind="stable")[:, :k]
    kth = np.take_along_axis(d, matches[:, -1:], axis=1)
    tied = d <= kth + _TIE_TOLERANCE
    i, j = np.nonzero(tied)
    return matches, i, j, 1.0 / tied.sum(axis=1)[i]


def _balance_stats(
    X_t: np.ndarray,
    X_c: np.ndarray,
    matches: np.ndarray,
    names: Sequence[str],
    failures: Optional[list] = None,
    pairs: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> pd.DataFrame:
    rows = []
    for j, name in enumerate(names):
        smd_pre = _standardised_diff(X_t[:, j], X_c[:, j])
        if pairs is None:
            matched_c = X_c[matches.flatten(), j]
            matched_t = np.repeat(X_t[:, j], matches.shape[1])
            smd_post = _standardised_diff(matched_t, matched_c)
        else:
            i, c, wt = pairs
            matched_c = X_c[c, j]
            smd_post = _weighted_smd(X_t[i, j], matched_c, wt)
        ks_pre = _ks_p(X_t[:, j], X_c[:, j], failures=failures)
        if pairs is None:
            ks_post = _ks_p(X_t[:, j], matched_c, failures=failures)
        else:
            ks_post = _weighted_ks_p(X_t[:, j], matched_c, wt, matches.size)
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
    X_t: np.ndarray,
    X_c: np.ndarray,
    w: np.ndarray,
    k_nn: int,
    names: Sequence[str],
    ties: str = "first",
) -> float:
    matches, *pairs = _matched_pairs(X_t, X_c, w, k_nn, ties)
    bal = _balance_stats(
        X_t,
        X_c,
        matches,
        names,
        pairs=None if ties == "first" else (pairs[0], pairs[1], pairs[2]),
    )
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
    ties: Literal["first", "all"] = "all",
    weight_vector: Optional[Sequence[float]] = None,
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
    ties : {"all", "first"}, default "all"
        ``"all"``: every control whose squared distance is within 1e-5 of
        the k-th smallest, weighted equally: the default of R
        ``Matching::Match`` (``ties = TRUE``) and of ``sp.match``.
        ``"first"``: exactly ``k`` controls per treated unit, whichever of
        the tied ones comes out. With discrete covariates the two can differ
        a lot. The rule also applies inside the genetic search, so it can
        change the weights found.

        .. versionchanged:: 1.63.0
            The default was ``"first"``.
    weight_vector : sequence of float, optional
        The diagonal of ``W``, one non-negative number per covariate (after
        categorical ones are expanded). It replaces the genetic search, so
        the result is deterministic: ``Matching::Match(Weight = 3,
        Weight.matrix = diag(w))``, e.g. with the diagonal of
        ``GenMatch()$Weight.matrix``.

    Returns
    -------
    GenMatchResult

    Notes
    -----
    Degenerate Kolmogorov-Smirnov balance tests fall back to p=1.0 with
    a ``StatsPAIWarning``; failures in the final balance table are
    counted in ``result.detail['ks_test_failures']``.

    .. versionadded:: 1.62.0
        ``ties`` and ``weight_vector``.

    .. versionchanged:: 1.62.0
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
    if ties not in ("first", "all"):
        raise MethodIncompatibility(
            f"genmatch: ties must be 'first' or 'all', got {ties!r}.",
            recovery_hint="'all' averages the tied controls, as R Matching does.",
        )
    cov = list(covariates)
    fixed = None
    if weight_vector is not None:
        fixed = np.asarray(weight_vector, dtype=float)
        if (
            fixed.shape != (len(cov),)
            or not np.all(np.isfinite(fixed))
            or np.any(fixed < 0)
            or not np.any(fixed > 0)
        ):
            raise MethodIncompatibility(
                f"genmatch: weight_vector must hold {len(cov)} non-negative "
                f"numbers, one per covariate ({', '.join(cov)}), not all zero.",
                recovery_hint="Pass the diagonal of the weight matrix.",
            )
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
    if fixed is not None:
        population, generations = fixed[None, :], 0
    fitness = np.array([_fitness(X_t, X_c, w, k, cov, ties) for w in population])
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
        fitness = np.array([_fitness(X_t, X_c, w, k, cov, ties) for w in population])

    best = population[np.argmax(fitness)]
    matches, *pairs = _matched_pairs(X_t, X_c, best, k, ties)
    ks_failures: list = []
    balance = _balance_stats(
        X_t,
        X_c,
        matches,
        cov,
        failures=ks_failures,
        pairs=None if ties == "first" else (pairs[0], pairs[1], pairs[2]),
    )

    # ATT estimation
    Y_t = Y[idx_t]
    pair_t, pair_c, pair_w = pairs
    if ties == "first":
        Y_c_match = Y[idx_c[matches]].mean(axis=1)
    else:
        Y_c_match = np.bincount(
            pair_t, weights=pair_w * Y[idx_c[pair_c]], minlength=len(idx_t)
        )
    att = float(np.mean(Y_t - Y_c_match))
    # Matched-pair standard error: sd(Y_t - Y_c) / sqrt(n_pairs). This is
    # NOT the Abadie-Imbens variance (which adds the reused-control term),
    # and it is not a bootstrap. It conditions on both the realised match
    # structure and the fitted covariate weights, and genetic matching
    # matches with replacement, so it is anti-conservative -- see the
    # warning on GenMatchResult for the measured coverage.
    diffs = Y_t - Y_c_match
    att_se = float(np.std(diffs, ddof=1) / np.sqrt(len(diffs)))

    n_reused = int(len(pair_c) - len(np.unique(pair_c)))
    if n_reused > 0:
        warnings.warn(
            f"sp.genmatch: att_se is the matched-pair standard error, not a "
            f"bootstrap. {n_reused} of {len(pair_c)} matches reuse "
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
            "ties": ties,
            # positions among the treated and among the controls
            "pairs": pd.DataFrame(
                {"treated": pair_t, "control": pair_c, "weight": pair_w}
            ),
        },
    )
    with_level(_result, alpha)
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
                "ties": ties,
                "weight_vector": None if fixed is None else fixed.tolist(),
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result


__all__ = ["genmatch", "GenMatchResult"]
