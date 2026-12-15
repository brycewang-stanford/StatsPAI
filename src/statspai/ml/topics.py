"""``sp.topic_model``: topics of a matrix of counts by posterior maximisation.

Taddy (2012): each row of counts is multinomial with probabilities
``sum_k w_ik theta_k``; weights and topics have Dirichlet priors and the
maximum is taken in the natural exponential family parametrisation, where it
never lies on the boundary. R equivalent: ``maptpx::topics``. Written from the
paper.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import gammaln

from .._frame_input import accepts_frames
from .._input_validation import check_columns
from .._result_serialize import ResultProtocolMixin
from ..exceptions import (
    ColumnNotFound,
    ConvergenceWarning,
    DataInsufficient,
    MethodIncompatibility,
)

__all__ = ["topic_model", "TopicModelResult"]


class _Counts:
    """Non-zero counts, with their positions."""

    def __init__(self, C: Any) -> None:
        M = sparse.csr_matrix(C, dtype=float)
        M.sum_duplicates()
        M.eliminate_zeros()
        self.M = M
        self.n, self.p = M.shape
        self.row = np.repeat(np.arange(self.n), np.diff(M.indptr))
        self.col = M.indices
        self.x = M.data
        self.total = np.asarray(M.sum(axis=1)).ravel()

    def fitted(self, theta: np.ndarray, omega: np.ndarray) -> np.ndarray:
        out = np.empty(len(self.x))
        for a in range(0, len(out), 200_000):
            s = slice(a, a + 200_000)
            out[s] = np.einsum("ij,ij->i", omega[self.row[s]], theta[self.col[s]])
        return out

    def ratio(self, q: np.ndarray) -> Any:
        return sparse.csr_matrix(
            (self.x / q, self.M.indices, self.M.indptr), shape=self.M.shape
        )


def _posterior(c: _Counts, theta: np.ndarray, omega: np.ndarray, a: float) -> float:
    K = theta.shape[1]
    out = c.x @ np.log(c.fitted(theta, omega))
    return float(out + a * np.log(theta).sum() + np.log(omega).sum() / K)


def _em(
    c: _Counts, theta: np.ndarray, omega: np.ndarray, a: float, fixed: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """One EM step: expected counts plus the prior counts, rescaled."""
    K = theta.shape[1]
    R = c.ratio(c.fitted(theta, omega))
    w = omega * (R @ theta) + 1.0 / K
    if not fixed:
        t = theta * (R.T @ omega) + a
        theta = t / t.sum(axis=0)
    return theta, w / w.sum(axis=1, keepdims=True)


def _jump(v0: Any, v1: Any, v2: Any, step: float) -> np.ndarray:
    """Extrapolation of three iterates on the log scale."""
    l0, l1, l2 = np.log(v0), np.log(v1), np.log(v2)
    out = l0 + 2 * step * (l1 - l0) + step**2 * (l2 - 2 * l1 + l0)
    return np.asarray(out)


def _maximise(
    c: _Counts,
    theta: np.ndarray,
    omega: np.ndarray,
    a: float,
    tol: float,
    max_iter: int,
    fixed: bool = False,
) -> Tuple[np.ndarray, np.ndarray, float, int, bool]:
    """EM with squared extrapolation; every accepted step raises the
    posterior. Stops when neither parameter moves by more than ``tol``."""
    value = _posterior(c, theta, omega, a)
    reach = 4.0
    for it in range(1, max_iter + 1):
        t1, w1 = _em(c, theta, omega, a, fixed)
        t2, w2 = _em(c, t1, w1, a, fixed)
        move = max(
            float(np.abs(w2 - w1).max(initial=0.0)),
            0.0 if fixed else float(np.abs(t2 - t1).max()),
        )
        if move <= tol:
            return t2, w2, _posterior(c, t2, w2, a), it, True
        # step length from the two differences, on the log scale
        r2 = float(((np.log(w1) - np.log(omega)) ** 2).sum())
        v2 = float(((np.log(w2) - 2 * np.log(w1) + np.log(omega)) ** 2).sum())
        if not fixed:
            r2 += float(((np.log(t1) - np.log(theta)) ** 2).sum())
            v2 += float(((np.log(t2) - 2 * np.log(t1) + np.log(theta)) ** 2).sum())
        step = min(max(np.sqrt(r2 / v2), 1.0), reach) if v2 > 0 else 1.0
        new: Any = None
        if step > 1.0:
            lw = _jump(omega, w1, w2, step)
            w = np.exp(lw - lw.max(axis=1, keepdims=True))
            t = theta
            if not fixed:
                lt = _jump(theta, t1, t2, step)
                t = np.exp(lt - lt.max(axis=0))
                t = np.maximum(t / t.sum(axis=0), 1e-300)
            w = np.maximum(w / w.sum(axis=1, keepdims=True), 1e-300)
            t, w = _em(c, t, w, a, fixed)
            got = _posterior(c, t, w, a)
            if np.isfinite(got) and got >= value:
                new = (t, w, got)
                if step >= reach:
                    reach *= 4.0
            else:
                reach = max(reach / 4.0, 1.0)
        if new is None:
            new = (t2, w2, _posterior(c, t2, w2, a))
            reach = max(reach, 4.0)
        theta, omega, value = new
    return theta, omega, value, max_iter, False


def _log_evidence(
    c: _Counts, theta: np.ndarray, omega: np.ndarray, a: float, value: float
) -> float:
    """Laplace approximation of the log marginal likelihood, up to the
    multinomial coefficients, with the block-diagonal Hessian (equations 12
    to 14 of the paper)."""
    p, K = theta.shape
    n = c.n
    q = c.fitted(theta, omega)
    out = value
    out += n * (gammaln(K + 1.0) - K * gammaln(1.0 / K + 1.0))
    out += K * (gammaln(p * (a + 1.0)) - p * gammaln(a + 1.0)) + gammaln(K + 1.0)
    H = np.zeros((p, K, K))
    P = np.zeros((n, K, K))
    for k in range(K):
        for h in range(k, K):
            v = c.x / q**2
            by_col = np.bincount(
                c.col, v * omega[c.row, k] * omega[c.row, h], minlength=p
            )
            by_row = np.bincount(
                c.row, v * theta[c.col, k] * theta[c.col, h], minlength=n
            )
            H[:, k, h] = H[:, h, k] = by_col
            P[:, k, h] = P[:, h, k] = (
                omega[:, k] * omega[:, h] * (by_row - c.total - 1.0)
            )
    diag = np.arange(K)
    H[:, diag, diag] += a / theta**2
    P[:, diag, diag] += omega
    share = omega * (c.ratio(q) @ theta)  # expected tokens of each topic
    P[:, diag, diag] -= share - omega * c.total[:, None]
    out -= 0.5 * np.linalg.slogdet(H)[1].sum()
    if K > 1:
        out -= 0.5 * np.linalg.slogdet(P[:, 1:, 1:])[1].sum()
    size = K * p + int((omega > 1e-3).sum()) - n
    return float(out + 0.5 * size * np.log(2.0 * np.pi))


def _dispersion(c: _Counts, theta: np.ndarray, omega: np.ndarray) -> Dict[str, float]:
    """Mean squared adjusted residual (equation 15) and the test of one."""
    from scipy.stats import chi2

    total, cells = 0.0, 0
    for a in range(0, c.n, 512):
        s = slice(a, min(a + 512, c.n))
        q = omega[s] @ theta.T
        m = c.total[s][:, None]
        hat = q * m
        x = c.M[s].toarray()
        spread = np.where(hat > 0, hat * (1.0 - q), 1.0)
        total += float((((x - hat) ** 2) / spread).sum())
        cells += int((hat > 0.01).sum())
    p, K = theta.shape
    df = cells - (K * p + int((omega > 1e-3).sum()) - c.n)
    if df <= 0:
        return {"dispersion": np.nan, "df": float(df), "pvalue": np.nan}
    return {
        "dispersion": total / df,
        "df": float(df),
        "pvalue": float(chi2.sf(total, df)),
    }


@dataclass(repr=False)
class TopicModelResult(ResultProtocolMixin):
    """Fit returned by :func:`statspai.topic_model`.

    Attributes
    ----------
    topics : pandas.DataFrame
        Probability of each word (rows) in each topic (columns). Topics are
        ordered by how much of the corpus they take.
    weights : pandas.DataFrame
        Share of each topic in each row of the counts.
    log_posterior : float
        At the solution, without constants.
    selection : pandas.DataFrame
        For each number of topics tried: log posterior, log Bayes factor
        against one topic, residual dispersion with its test.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> P = np.array([[.5, .4, .05, .05], [.05, .05, .4, .5]])
    >>> C = np.array([rng.multinomial(40, P[i % 2]) for i in range(40)])
    >>> d = pd.DataFrame(C, columns=["tax", "budget", "goal", "match"])
    >>> fit = sp.topic_model(d, n_topics=2, seed=0)
    >>> sorted(sorted(w) for w in fit.top_words(2).values())
    [['budget', 'tax'], ['goal', 'match']]
    """

    _citation_keys = ("taddy2012estimation",)

    topics: pd.DataFrame
    weights: pd.DataFrame
    log_posterior: float
    selection: pd.DataFrame
    n_topics: int
    words: List[Any]
    n_obs: int
    converged: bool
    n_iter: int
    prior: float
    model_info: Dict[str, Any] = field(default_factory=dict)
    _share: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)

    def top_words(self, n: int = 10, by: str = "lift") -> Dict[str, List[Any]]:
        """The ``n`` leading words of each topic: by lift, the probability in
        the topic over the share in the corpus (``'lift'``), or by the
        probability itself (``'probability'``)."""
        if by not in ("lift", "probability"):
            raise MethodIncompatibility(
                f"topic_model: by must be 'lift' or 'probability', got {by!r}."
            )
        T = self.topics.to_numpy()
        if by == "lift":
            T = T / self._share[:, None]
        order = np.argsort(-T, axis=0, kind="stable")[:n]
        return {
            str(k): [self.words[i] for i in order[:, j]]
            for j, k in enumerate(self.topics.columns)
        }

    @accepts_frames
    def predict(self, counts: Any) -> pd.DataFrame:
        """Topic shares of new rows of counts, with the topics held fixed.
        ``counts`` is a DataFrame that holds the words, or a matrix with the
        words in the order of the fit."""
        C, _, index = _read(counts, self.words, "topic_model predict()")
        c = _Counts(C)
        K = self.n_topics
        start = np.full((c.n, K), 1.0 / K)
        theta = self.topics.to_numpy()
        _, omega, _, _, done = _maximise(
            c, theta, start, self.prior, 1e-10, 5000, fixed=True
        )
        if not done:
            warnings.warn(
                "topic_model: the shares of the new rows did not converge.",
                ConvergenceWarning,
                stacklevel=2,
            )
        return pd.DataFrame(omega, index=index, columns=self.topics.columns)

    @property
    def params(self) -> pd.Series:
        """Word probabilities, indexed by topic and word."""
        return self.topics.T.stack()

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """One row per topic and word: probability and lift."""
        out = self.topics.rename_axis(index="word", columns="topic")
        long = out.T.stack().rename("probability").reset_index()
        share = pd.Series(self._share, index=self.words)
        long["lift"] = long["probability"] / long["word"].map(share)
        return long

    def summary(self) -> str:
        lines = [
            "Topic model",
            "-" * 60,
            f"Rows              : {self.n_obs}",
            f"Words             : {len(self.words)}",
            f"Topics            : {self.n_topics}",
            f"Log posterior     : {self.log_posterior:.6g}",
            "",
            "Words with the highest lift",
        ]
        share = self.weights.mean()
        for k, words in self.top_words(6).items():
            lines.append(f"{k} ({share[k]:.1%}): " + ", ".join(map(str, words)))
        if len(self.selection) > 1:
            table = self.selection.to_string(
                index=False, float_format=lambda v: f"{v:.5g}"
            )
            lines += ["", "Number of topics", table]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


def _read(
    counts: Any, words: Optional[Sequence[Any]], function: str
) -> Tuple[Any, List[Any], Any]:
    index = None
    if isinstance(counts, pd.DataFrame):
        names = list(counts.columns) if words is None else list(words)
        absent = [c for c in names if c not in counts.columns]
        if absent and words is not None and "predict" in function:
            raise ColumnNotFound.from_missing(
                absent, list(counts.columns), context=function
            )
        check_columns(counts, {"words": names}, function=function)
        index = counts.index
        try:
            C: Any = counts[names].to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise MethodIncompatibility(
                f"{function}: the counts must be numbers.",
                recovery_hint="Name the columns of counts in words=.",
            ) from exc
    else:
        C = counts if sparse.issparse(counts) else np.asarray(counts, dtype=float)
        if C.ndim != 2:
            raise MethodIncompatibility(f"{function}: counts must have two dimensions.")
        names = list(range(C.shape[1])) if words is None else list(words)
        if len(names) != C.shape[1]:
            raise MethodIncompatibility(
                f"{function}: {len(names)} words for {C.shape[1]} columns."
            )
    values = C.data if sparse.issparse(C) else C
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise MethodIncompatibility(
            f"{function}: counts must be finite and not negative.",
            recovery_hint="Replace missing counts by 0.",
        )
    return C, names, index


def _starts(
    c: _Counts, K: int, rng: np.random.Generator, n_init: int
) -> List[np.ndarray]:
    """Starting topics: the corpus shares blended with the shares in rows
    that are far from each other."""
    P = c.M.multiply(1.0 / np.maximum(c.total, 1.0)[:, None]).tocsr()
    base = np.asarray(c.M.sum(axis=0)).ravel() / c.total.sum()
    rows = np.flatnonzero(c.total > 0)
    root = P[rows].sqrt()
    out = []
    for _ in range(n_init):
        pick = [int(rng.integers(len(rows)))]
        near = np.asarray(2 - 2 * (root @ root[pick[0]].T).todense()).ravel()
        while len(pick) < K:
            w = np.maximum(near, 0)
            w = w / w.sum() if w.sum() > 1e-10 else np.full(len(rows), 1 / len(rows))
            pick.append(int(rng.choice(len(rows), p=w)))
            new = np.asarray(2 - 2 * (root @ root[pick[-1]].T).todense()).ravel()
            near = np.minimum(near, new)
        T = 0.5 * np.asarray(P[rows[pick]].todense()).T + 0.5 * base[:, None]
        T = T + 1e-3 / c.p
        out.append(T / T.sum(axis=0))
    return out


def topic_model(
    counts: Any,
    n_topics: Union[int, Sequence[int]],
    *,
    select: str = "bayes_factor",
    words: Optional[Sequence[Any]] = None,
    prior: Optional[float] = None,
    start: Any = None,
    n_init: int = 5,
    tol: float = 1e-7,
    max_iter: int = 5000,
    seed: Optional[int] = 0,
) -> TopicModelResult:
    """Topic model of a matrix of counts (latent Dirichlet allocation).

    Each row of counts (a document, a basket, a speaker) mixes a few topics,
    and each topic is a probability distribution over the columns (words).
    Topics and weights are the joint posterior mode [@taddy2012estimation],
    as in R's ``maptpx::topics``, not the variational approximation of
    ``sklearn.decomposition.LatentDirichletAllocation``.

    Parameters
    ----------
    counts : pandas.DataFrame, array or scipy sparse matrix
        Rows by words. From raw texts, build it with
        ``sklearn.feature_extraction.text.CountVectorizer``.
    n_topics : int or sequence of int
        Number of topics. Several values are compared by ``select``.
    select : {'bayes_factor', 'dispersion'}, default 'bayes_factor'
        ``'bayes_factor'`` keeps the number with the largest approximate
        Bayes factor, as ``maptpx``. ``'dispersion'`` keeps the smallest one
        that is not rejected at 5 percent by the test of residual
        dispersion, or the largest one tried.
    words : sequence, optional
        Columns of the DataFrame that hold the counts (default all), or the
        names of the columns of a matrix.
    prior : float, optional
        Concentration of the Dirichlet prior of each topic; by default
        ``1 / (n_topics * n_words)``. The weights of a row have
        concentration ``1 / n_topics``.
    start : array, optional
        Words by topics, starting probabilities, for a single ``n_topics``.
    n_init : int, default 5
        Random starts; the best solution is kept. The posterior has many
        modes.
    tol : float, default 1e-7
        Stop when no probability moves by more than this.
    max_iter : int, default 5000
    seed : int, default 0

    Returns
    -------
    TopicModelResult

    Notes
    -----
    The mode is taken in the natural exponential family parametrisation.
    This adds the concentration itself, not the concentration minus one, to
    the expected counts, so no probability is zero.

    The Bayes factor follows equations 12 to 14 of the paper: a Laplace
    approximation whose Hessian leaves out the blocks between topics and
    weights. ``maptpx`` (1.9-7) reports other numbers for the same solution;
    they change with its tuning constant ``dcut`` in a way the paper does not
    describe, and are not reproduced. The approximation finds the number of
    topics when rows are long and the vocabulary is large (200 and 1,000
    words in the simulations of the paper). With a vocabulary of a hundred
    words or less it can keep rising slowly past the true number: look for
    the point where it stops rising fast, or use ``select='dispersion'``.

    The dispersion is equation 15, the mean squared adjusted residual; a
    value above one says that the topics do not account for all the
    variation. Its degrees of freedom are the cells with an expected count
    above 0.01 less the number of free parameters, ``K p`` plus the weights
    above 0.001 less one per row.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> P = np.array([[.6, .3, .05, .05], [.05, .05, .3, .6]])
    >>> C = np.array([rng.multinomial(50, P[i % 2]) for i in range(40)])
    >>> d = pd.DataFrame(C, columns=["tax", "budget", "goal", "match"])
    >>> fit = sp.topic_model(d, n_topics=2)
    >>> bool(fit.weights.max(axis=1).min() > 0.8)
    True
    >>> new = pd.DataFrame([[30, 15, 1, 2]], columns=d.columns)
    >>> fit.predict(new).shape
    (1, 2)

    References
    ----------
    [@taddy2012estimation]
    """
    if select not in ("bayes_factor", "dispersion"):
        raise MethodIncompatibility(
            "topic_model: select must be 'bayes_factor' or 'dispersion', got "
            f"{select!r}."
        )
    C, names, index = _read(counts, words, "topic_model")
    c = _Counts(C)
    Ks = sorted({int(k) for k in np.atleast_1d(np.asarray(n_topics))})
    if Ks[0] < 1:
        raise MethodIncompatibility("topic_model: n_topics must be at least 1.")
    use = np.asarray(c.M.sum(axis=0)).ravel() > 0
    if not use.all():
        gone = [str(v) for v, u in zip(names, use) if not u]
        warnings.warn(
            f"topic_model: {len(gone)} words never occur and were dropped "
            f"({', '.join(gone[:5])}).",
            UserWarning,
            stacklevel=3,
        )
        c = _Counts(c.M[:, use])
        names = [v for v, u in zip(names, use) if u]
    if c.p < 2 or c.n < 2:
        raise DataInsufficient("topic_model: at least two rows and two words.")
    if Ks[-1] >= min(c.n, c.p) and Ks[-1] > 1:
        raise MethodIncompatibility(
            f"topic_model: {Ks[-1]} topics with {c.n} rows and {c.p} words.",
            recovery_hint="Use fewer topics than rows and words.",
        )
    if prior is not None and not prior > 0:
        raise MethodIncompatibility("topic_model: prior must be positive.")
    if start is not None and len(Ks) > 1:
        raise MethodIncompatibility("topic_model: start= needs a single n_topics.")
    rng = np.random.default_rng(seed)

    def solve(K: int) -> Tuple[Any, float]:
        a = 1.0 / (K * c.p) if prior is None else float(prior)
        if K == 1:
            begins = [np.full((c.p, 1), 1.0 / c.p)]
        elif start is not None:
            T = np.asarray(start, dtype=float)
            if T.shape[0] == len(use) and not use.all():
                T = T[use]
            if T.shape != (c.p, K) or not np.all(T > 0):
                raise MethodIncompatibility(
                    f"topic_model: start must be a {c.p} by {K} table of positive "
                    "numbers."
                )
            begins = [T / T.sum(axis=0)]
        else:
            begins = _starts(c, K, rng, max(int(n_init), 1))
        found = []
        for T in begins:
            W = np.full((c.n, K), 1.0 / K)
            rough = 1e-4 if len(begins) > 1 else tol
            found.append(_maximise(c, T, W, a, rough, max_iter))
        best = max(found, key=lambda f: f[2])
        if len(begins) > 1:
            best = _maximise(c, best[0], best[1], a, tol, max_iter)
        return best, a

    table, fits = [], {}
    null, a0 = solve(1)
    base = _log_evidence(c, null[0], null[1], a0, null[2])
    for K in Ks:
        fit, a = (null, a0) if K == 1 else solve(K)
        fits[K] = (fit, a)
        row = {
            "n_topics": K,
            "log_posterior": fit[2],
            "log_bayes_factor": _log_evidence(c, fit[0], fit[1], a, fit[2]) - base,
        }
        table.append({**row, **_dispersion(c, fit[0], fit[1])})
    selection = pd.DataFrame(table)
    at = int(selection["log_bayes_factor"].to_numpy().argmax())
    if select == "dispersion":
        fine = np.flatnonzero(selection["pvalue"].to_numpy() > 0.05)
        at = int(fine[0]) if len(fine) else len(Ks) - 1
    K = Ks[at]
    (theta, omega, value, it, done), a = fits[K]
    if not done:
        warnings.warn(
            f"topic_model: no convergence in {max_iter} iterations.",
            ConvergenceWarning,
            stacklevel=3,
        )
    order = np.argsort(-omega.sum(axis=0), kind="stable")
    labels = [f"topic{k + 1}" for k in range(K)]
    share = np.asarray(c.M.sum(axis=0)).ravel() / c.total.sum()
    return TopicModelResult(
        topics=pd.DataFrame(theta[:, order], index=names, columns=labels),
        weights=pd.DataFrame(omega[:, order], index=index, columns=labels),
        log_posterior=value,
        selection=selection,
        n_topics=K,
        words=names,
        n_obs=c.n,
        converged=done,
        n_iter=it,
        prior=a,
        model_info={
            "seed": seed,
            "select": select,
            "n_init": 1 if start is not None else n_init,
        },
        _share=share,
    )
