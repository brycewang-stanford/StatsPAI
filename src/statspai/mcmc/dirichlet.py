"""
Dirichlet tools: ``sp.dirichlet_multinomial`` (the conjugate posterior of
category probabilities) and ``sp.dirichlet_mle`` (maximum likelihood fit of
a Dirichlet distribution to compositional data).

With counts ``y = (y_1, ..., y_K)`` from a multinomial with probabilities
``p`` and the prior ``p ~ Dirichlet(a)``, the posterior is
``Dirichlet(a + y)``; each ``p_k`` is ``Beta(a_k + y_k, A - a_k - y_k)``
with ``A = sum(a + y)``. The marginal likelihood of the observed sequence
is ``G(sum a) / G(sum a + n) * prod G(a_k + y_k) / G(a_k)``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import special

from .._deferred import stats
from .._input_validation import weight_rule
from .._result_serialize import ResultProtocolMixin
from ..exceptions import ConvergenceWarning, DataInsufficient, MethodIncompatibility


def _names(given: Optional[Sequence[str]], fallback: Any, k: int) -> List[str]:
    if given is not None:
        out = [str(v) for v in given]
        if len(out) != k:
            raise MethodIncompatibility(
                f"names has {len(out)} entries for {k} categories."
            )
        return out
    if isinstance(fallback, (pd.Series, pd.DataFrame)):
        idx = fallback.index if isinstance(fallback, pd.Series) else fallback.columns
        return [str(v) for v in idx]
    return [f"p{j + 1}" for j in range(k)]


# --------------------------------------------------------------------------
# conjugate posterior
# --------------------------------------------------------------------------


@dataclass
class DirichletMultinomialResult(ResultProtocolMixin):
    """Result of :func:`dirichlet_multinomial`.

    Attributes
    ----------
    table : DataFrame
        One row per category: ``mean``, ``sd``, ``lower``, ``median``,
        ``upper`` of its posterior probability (exact Beta marginals).
    alpha_prior, alpha_post : Series
        Dirichlet parameters before and after the counts.
    log_marginal_likelihood : float
        ``log p(y)`` of the observed sequence (no multinomial
        coefficient, the convention of Bayes factors between priors).
    counts : Series
    level : float

    Examples
    --------
    >>> import statspai as sp
    >>> fit = sp.dirichlet_multinomial([2, 2, 1], prior=[1.0, 1.0, 1.0])
    >>> [round(v, 4) for v in fit.table["mean"]]
    [0.375, 0.375, 0.25]
    >>> round(fit.predictive([1, 0, 0]), 4)
    0.375
    """

    table: pd.DataFrame
    alpha_prior: pd.Series
    alpha_post: pd.Series
    log_marginal_likelihood: float
    counts: pd.Series
    level: float = 0.95
    model_info: Dict[str, Any] = field(default_factory=dict)

    def predictive(self, new_counts: Sequence[float], log: bool = False) -> float:
        """Posterior predictive probability of a vector of future counts.

        The Dirichlet-multinomial probability, multinomial coefficient
        included: ``n! / prod y0_k! * G(A) / G(A + n) *
        prod G(a_k + y0_k) / G(a_k)`` with ``a`` the posterior parameters.
        """
        y0 = _counts(new_counts, len(self.alpha_post))
        a = self.alpha_post.to_numpy(dtype=float)
        m0 = y0.sum()
        val = (
            special.gammaln(m0 + 1.0)
            - special.gammaln(y0 + 1.0).sum()
            + special.gammaln(a.sum())
            - special.gammaln(a.sum() + m0)
            + (special.gammaln(a + y0) - special.gammaln(a)).sum()
        )
        return float(val if log else np.exp(val))

    def sample(self, draws: int = 1000, seed: Optional[int] = None) -> pd.DataFrame:
        """Independent draws of the probabilities from the posterior."""
        if int(draws) < 1:
            raise MethodIncompatibility(
                f"DirichletMultinomialResult.sample: draws must be a positive "
                f"integer, got {draws!r}."
            )
        rng = np.random.default_rng(seed)
        out = rng.dirichlet(self.alpha_post.to_numpy(dtype=float), size=int(draws))
        return pd.DataFrame(out, columns=self.alpha_post.index)

    def summary(self) -> str:
        return "\n".join(
            [
                "Dirichlet-multinomial conjugate posterior",
                f"  n = {int(self.counts.sum())}, log marginal likelihood = "
                f"{self.log_marginal_likelihood:.4f}",
                "",
                self.table.round(4).to_string(),
            ]
        )

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return self.summary()


def _counts(values: Any, k: Optional[int] = None) -> np.ndarray:
    y = np.asarray(values, dtype=float).reshape(-1)
    if k is not None and y.size != k:
        raise MethodIncompatibility(f"Expected {k} counts; got {y.size}.")
    if y.size < 2:
        raise MethodIncompatibility("At least two categories are needed.")
    if not np.all(np.isfinite(y)) or (y < 0).any() or np.any(y != np.round(y)):
        raise MethodIncompatibility("Counts must be non-negative whole numbers.")
    return y


def dirichlet_multinomial(
    counts: Any,
    prior: Any = 1.0,
    level: float = 0.95,
    names: Optional[Sequence[str]] = None,
) -> DirichletMultinomialResult:
    """Conjugate posterior of multinomial probabilities under a Dirichlet prior.

    Parameters
    ----------
    counts : sequence of int, Series or 1-D array
        Observed count of each category.
    prior : float or sequence of float, default 1
        Dirichlet parameters ``a``; a scalar is the same for every category
        (1 is the uniform prior on the simplex, 0.5 Jeffreys').
        ``sp.dirichlet_mle(...).alpha`` gives a prior fitted to
        compositional data, as in the betting-odds example of
        Ramirez-Hassan's chapter 3.
    level : float, default 0.95
        Mass of the equal-tailed credible intervals.
    names : sequence of str, optional
        Category labels; defaults to the index of ``counts`` or ``p1``...

    Returns
    -------
    DirichletMultinomialResult

    Notes
    -----
    The posterior is ``Dirichlet(a + y)``, so the probability of category
    ``k`` is ``Beta(a_k + y_k, A - a_k - y_k)`` with ``A = sum(a + y)``:
    mean ``(a_k + y_k) / A``, variance ``mean (1 - mean) / (A + 1)``.
    The intervals are Beta quantiles. Everything is closed form.

    Examples
    --------
    >>> import statspai as sp
    >>> fit = sp.dirichlet_multinomial([2, 2, 1], prior=2.0,
    ...                                names=["home", "draw", "away"])
    >>> list(fit.table.index)
    ['home', 'draw', 'away']
    >>> round(float(fit.alpha_post.sum()), 1)
    11.0
    """
    y = _counts(counts)
    k = y.size
    a = np.asarray(prior, dtype=float).reshape(-1)
    if a.size == 1:
        a = np.full(k, float(a[0]))
    if a.size != k:
        raise MethodIncompatibility(f"prior has {a.size} values for {k} categories.")
    if not np.all(np.isfinite(a)) or (a <= 0).any():
        raise MethodIncompatibility("The Dirichlet prior parameters must be positive.")
    if not 0.0 < level < 1.0:
        raise MethodIncompatibility(f"level must be in (0, 1); got {level}.")
    labels = _names(names, counts, k)
    post = a + y
    tot = post.sum()
    mean = post / tot
    sd = np.sqrt(mean * (1.0 - mean) / (tot + 1.0))
    lo = (1.0 - level) / 2.0
    beta = stats.beta(post, tot - post)
    table = pd.DataFrame(
        {
            "mean": mean,
            "sd": sd,
            "lower": beta.ppf(lo),
            "median": beta.ppf(0.5),
            "upper": beta.ppf(1.0 - lo),
        },
        index=labels,
    )
    log_ml = float(
        special.gammaln(a.sum())
        - special.gammaln(a.sum() + y.sum())
        + (special.gammaln(a + y) - special.gammaln(a)).sum()
    )
    return DirichletMultinomialResult(
        table=table,
        alpha_prior=pd.Series(a, index=labels),
        alpha_post=pd.Series(post, index=labels),
        log_marginal_likelihood=log_ml,
        counts=pd.Series(y, index=labels),
        level=level,
        model_info={
            "log_ml_counts": log_ml
            + float(special.gammaln(y.sum() + 1.0) - special.gammaln(y + 1.0).sum())
        },
    )


# --------------------------------------------------------------------------
# maximum likelihood
# --------------------------------------------------------------------------


@dataclass
class DirichletMLEResult(ResultProtocolMixin):
    """Result of :func:`dirichlet_mle`.

    Attributes
    ----------
    alpha : Series
        Maximum likelihood estimates of the Dirichlet parameters.
    std_errors : Series
        From the inverse of the observed (= expected) information.
    precision : float
        ``sum(alpha)``, R ``sirt::dirichlet.mle``'s ``alpha0``.
    mean : Series
        ``alpha / sum(alpha)``, the fitted mean composition.
    loglik : float
    n_obs : int
    converged : bool
    iterations : int
    vcov : DataFrame

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> x = np.random.default_rng(0).dirichlet([2.0, 3.0, 5.0], size=500)
    >>> fit = sp.dirichlet_mle(x)
    >>> fit.alpha.shape
    (3,)
    """

    alpha: pd.Series
    std_errors: pd.Series
    precision: float
    mean: pd.Series
    loglik: float
    n_obs: int
    converged: bool
    iterations: int
    vcov: pd.DataFrame
    model_info: Dict[str, Any] = field(default_factory=dict)

    @property
    def params(self) -> pd.Series:
        return self.alpha

    def summary(self) -> str:
        tab = pd.DataFrame({"alpha": self.alpha, "std_err": self.std_errors})
        return "\n".join(
            [
                "Dirichlet distribution, maximum likelihood",
                f"  n = {self.n_obs}, log likelihood = {self.loglik:.4f}, "
                f"precision sum(alpha) = {self.precision:.4f}",
                "",
                tab.round(4).to_string(),
            ]
        )

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return self.summary()


def _inv_digamma(y: np.ndarray) -> np.ndarray:
    """Inverse of the digamma function by Newton steps (Minka 2000)."""
    x = np.where(y >= -2.22, np.exp(y) + 0.5, -1.0 / (y - special.digamma(1.0)))
    for _ in range(6):
        x = x - (special.digamma(x) - y) / special.polygamma(1, x)
    return x


def _dirichlet_loglik(a: np.ndarray, s: np.ndarray) -> float:
    """Mean log density at ``a`` given the mean log shares ``s``."""
    return float(
        special.gammaln(a.sum()) - special.gammaln(a).sum() + ((a - 1.0) * s).sum()
    )


def _dirichlet_newton(a: np.ndarray, s: np.ndarray, maxiter: int, tol: float) -> tuple:
    """Maximise the Dirichlet log likelihood by Newton-Raphson on ``alpha``.

    The Hessian ``psi'(A) 1 1' - diag(psi'(a_k))`` is a diagonal plus a
    rank-one term, so the Newton step is solved in O(K) by the
    Sherman-Morrison formula (Minka 2000, section 1). The step is halved
    until ``alpha`` stays positive and the likelihood does not fall; if
    halving fails the iteration takes one step of Minka's fixed point
    ``a_k = psi^{-1}(psi(A) + s_k)`` instead (always ascending).

    Newton converges quadratically where the fixed point is linear with a
    rate near one when the Dirichlet is concentrated (sum of ``alpha`` in
    the thousands): the likelihood is then nearly flat along the precision
    direction. Iteration stops when the largest relative change is below
    ``tol``, or when it has reached the rounding floor (below 1e-8 and no
    longer shrinking), which for such fits lies near 1e-12.

    Returns ``(alpha, converged, iterations, last_change, n_fixed_point)``.
    """
    converged = False
    it, change, prev, n_fp = 0, np.inf, np.inf, 0
    f = _dirichlet_loglik(a, s)
    for it in range(1, maxiter + 1):
        A = a.sum()
        g = special.digamma(A) - special.digamma(a) + s
        q = -special.polygamma(1, a)
        z = float(special.polygamma(1, A))
        b = float((g / q).sum() / (1.0 / z + (1.0 / q).sum()))
        step = (g - b) / q
        new, f_new, t = a - step, -np.inf, 1.0
        while t > 1e-10:
            new = a - t * step
            if (new > 0).all() and np.all(np.isfinite(new)):
                f_new = _dirichlet_loglik(new, s)
                if f_new >= f - 1e-13 * max(1.0, abs(f)):
                    break
            t *= 0.5
        else:
            new = _inv_digamma(special.digamma(A) + s)
            f_new = _dirichlet_loglik(new, s)
            n_fp += 1
        prev, change = change, float(np.max(np.abs(new - a) / new))
        a, f = new, f_new
        if change < tol or (change < 1e-8 and change >= prev):
            converged = True
            break
    return a, converged, it, change, n_fp


@weight_rule("dirichlet_mle")
def dirichlet_mle(
    data: Any,
    weights: Optional[Any] = None,
    maxiter: int = 1000,
    tol: float = 1e-12,
    names: Optional[Sequence[str]] = None,
) -> DirichletMLEResult:
    """Maximum likelihood fit of a Dirichlet distribution to compositions.

    Parameters
    ----------
    data : DataFrame or 2-D array
        One composition per row: positive shares that sum to one (rows are
        divided by their sums; a zero share is refused, its log density is
        minus infinity).
    weights : array-like, optional
        Non-negative case weights (R ``sirt::dirichlet.mle(weights=)``).
    maxiter : int, default 1000
        Maximum number of Newton iterations.
    tol : float, default 1e-12
        Stop when the largest relative change of ``alpha`` is below this,
        or when the change has reached the rounding floor (below 1e-8 and
        no longer shrinking).
    names : sequence of str, optional
        Component labels; default the columns of ``data`` or ``a1``...

    Returns
    -------
    DirichletMLEResult

    Notes
    -----
    The log likelihood depends on the data only through the (weighted)
    mean log share ``s_k``:
    ``n [log G(A) - sum log G(a_k) + sum (a_k - 1) s_k]``, ``A = sum a``.
    It is concave in ``a``; the maximiser is found by Newton-Raphson on
    ``a`` with the diagonal-plus-rank-one Hessian solved in closed form
    (Minka 2000), step-halved to stay positive and ascending, with Minka's
    fixed point ``a_k = psi^{-1}(psi(A) + s_k)`` (the algorithm of R
    ``sirt::dirichlet.mle``) as the fallback step. Both reach the same
    maximum; Newton needs a handful of iterations even when the Dirichlet
    is concentrated (sum of ``alpha`` in the thousands), where the fixed
    point needs tens of thousands. Standard errors invert the information
    ``n [diag(psi'(a_k)) - psi'(A) 1 1']``.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> x = np.random.default_rng(1).dirichlet([1.0, 2.0], size=300)
    >>> fit = sp.dirichlet_mle(x, names=["a", "b"])
    >>> list(fit.alpha.index)
    ['a', 'b']
    """
    X = np.asarray(data, dtype=float)
    if X.ndim != 2 or X.shape[1] < 2:
        raise MethodIncompatibility(
            "data must be 2-D with one column per component (at least two)."
        )
    if not np.all(np.isfinite(X)):
        raise MethodIncompatibility("data contain missing or infinite values.")
    if (X <= 0).any():
        raise MethodIncompatibility(
            "Every share must be positive: the Dirichlet log density of a "
            "zero share is minus infinity. Replace zeros (e.g. by a small "
            "value and renormalise) before fitting."
        )
    X = X / X.sum(axis=1, keepdims=True)
    n, k = X.shape
    if weights is None:
        w = np.ones(n)
    else:
        w = np.asarray(weights, dtype=float).reshape(-1)
        if w.size != n or not np.all(np.isfinite(w)) or (w < 0).any():
            raise MethodIncompatibility(
                "weights must be finite, non-negative and one per row."
            )
    nw = float(w.sum())
    if n < 2 or nw <= 0:
        raise DataInsufficient("At least two compositions are needed.")
    s = (w[:, None] * np.log(X)).sum(axis=0) / nw
    # moment start (Minka 2000, eq. 21 / 23)
    m1 = (w[:, None] * X).sum(axis=0) / nw
    m2 = (w[:, None] * X**2).sum(axis=0) / nw
    with np.errstate(divide="ignore", invalid="ignore"):
        prec0 = np.median((m1 - m2) / (m2 - m1**2))
    a = m1 * (prec0 if np.isfinite(prec0) and prec0 > 0 else 1.0)
    a, converged, it, change, n_fp = _dirichlet_newton(a, s, int(maxiter), tol)
    if not converged:
        warnings.warn(
            f"dirichlet_mle did not converge in {maxiter} iterations "
            f"(last relative change {change:.2e}).",
            ConvergenceWarning,
            stacklevel=2,
        )
    A = a.sum()
    # sum of the (weighted) log densities
    loglik = float(
        nw * (special.gammaln(A) - special.gammaln(a).sum() + ((a - 1.0) * s).sum())
    )
    info = nw * (np.diag(special.polygamma(1, a)) - special.polygamma(1, A))
    vcov = np.linalg.inv(info)
    labels = _names(names, data, k)
    if names is None and not isinstance(data, pd.DataFrame):
        labels = [f"a{j + 1}" for j in range(k)]
    return DirichletMLEResult(
        alpha=pd.Series(a, index=labels),
        std_errors=pd.Series(np.sqrt(np.diag(vcov)), index=labels),
        precision=float(A),
        mean=pd.Series(a / A, index=labels),
        loglik=loglik,
        n_obs=int(n),
        converged=converged,
        iterations=it,
        vcov=pd.DataFrame(vcov, index=labels, columns=labels),
        model_info={
            "mean_log_share": pd.Series(s, index=labels),
            "algorithm": "newton",
            "fixed_point_steps": int(n_fp),
            "max_abs_score": float(
                np.max(np.abs(nw * (special.digamma(A) - special.digamma(a) + s)))
            ),
        },
    )
