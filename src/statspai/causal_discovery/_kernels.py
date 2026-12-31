"""Gaussian-kernel numerics behind the HSIC and KCI tests.

Pure array code: kernel matrices, the d-variable HSIC statistic with its
gamma approximation, and the conditional statistic of Zhang et al. (2011)
with the two null distributions the paper proposes. Data handling and the
result object live in :mod:`statspai.causal_discovery.kernel_tests`.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import linalg
from scipy.spatial.distance import pdist, squareform

from .._deferred import stats
from ..exceptions import DataInsufficient, MethodIncompatibility

Width = Union[str, float]

#: Ridge of the kernel regression on the conditioning set; the value of the
#: authors' code and of causal-learn.
RIDGE = 1e-3


def standardize(X: np.ndarray) -> np.ndarray:
    """Columns centred and scaled by the (n - 1) standard deviation."""
    sd = X.std(axis=0, ddof=1)
    return np.asarray((X - X.mean(axis=0)) / sd, dtype=float)


def squared_distances(X: np.ndarray) -> np.ndarray:
    """Pairwise squared Euclidean distances of the rows."""
    return np.asarray(squareform(pdist(X, "sqeuclidean")), dtype=float)


def center(K: np.ndarray) -> np.ndarray:
    """``H K H`` with ``H = I - 11'/n`` for a symmetric ``K``."""
    means = K.mean(axis=0)
    return np.asarray(K - means[None, :] - means[:, None] + means.mean())


# --------------------------------------------------------------------- #
#  Joint independence (HSIC / dHSIC)
# --------------------------------------------------------------------- #


def median_bandwidth(D2: np.ndarray) -> float:
    """``sqrt(median squared distance / 2)``, the median heuristic.

    The median runs over all pairs and is the upper of the two middle
    values when their number is even, as in ``dHSIC``. When more than half
    of the pairs coincide it would be zero, and the median of the nonzero
    distances is taken (``dHSIC`` uses 0.001 there).
    """
    upper = D2[np.triu_indices_from(D2, k=1)]
    for values in (upper, upper[upper > 0]):
        if values.size:
            mid = values.size // 2
            m = float(np.partition(values, mid)[mid])
            if m > 0:
                return float(np.sqrt(0.5 * m))
    return 1.0


def median_bandwidth_lingam(D2: np.ndarray) -> float:
    """The median heuristic as ``lingam`` computes it: over the first 100
    rows, nonzero distances only, the two middle values averaged."""
    D2 = D2[:100, :100]
    upper = D2[np.triu_indices_from(D2, k=1)]
    upper = upper[upper > 0]
    return float(np.sqrt(0.5 * np.median(upper))) if upper.size else 1.0


def hsic_statistic(kernels: Sequence[np.ndarray]) -> float:
    """V-statistic estimate of the d-variable HSIC (Pfister et al. 2018)."""
    n = kernels[0].shape[0]
    joint = np.ones((n, n))
    product_of_means = 1.0
    cross = np.ones(n)
    for K in kernels:
        joint = joint * K
        row = K.mean(axis=0)
        product_of_means *= float(row.mean())
        cross = cross * row
    return float(joint.mean() + product_of_means - 2.0 * cross.mean())


def hsic_gamma_moments(kernels: Sequence[np.ndarray]) -> Tuple[float, float]:
    """Mean and variance of ``n * HSIC`` under joint independence.

    Moments of Pfister et al. (2018) for kernels with unit diagonal, which
    for two variables are those of Gretton et al. (2008). The kernel
    expectations are plain averages over all pairs, the diagonal included,
    as in ``dHSIC``.
    """
    n = kernels[0].shape[0]
    e0 = np.array([K.mean() for K in kernels])  # E k(X, X')
    e1 = np.array([(K**2).mean() for K in kernels])  # E k(X, X')^2
    # E k(X, X') k(X, X'')
    e2 = np.array([(K.mean(axis=0) ** 2).mean() for K in kernels])
    return _gamma_mean(e0), _gamma_variance(e0, e1, e2, n)


def hsic_gamma_moments_pairs(kernels: Sequence[np.ndarray]) -> Tuple[float, float]:
    """The same moments for two kernels, estimated from distinct pairs only.

    The estimates of Gretton et al. (2008): the diagonal of the kernels is
    left out of their means, and the variance comes from the centred
    kernels. The two sets of moments agree to order ``1 / n``.
    """
    K, L = kernels
    n = K.shape[0]
    pairs = n * (n - 1.0)
    mu_k = (float(K.sum()) - float(np.trace(K))) / pairs
    mu_l = (float(L.sum()) - float(np.trace(L))) / pairs
    mean = (1.0 - mu_k) * (1.0 - mu_l)
    v = (center(K) * center(L)) ** 2
    variance = (float(v.sum()) - float(np.trace(v))) / pairs
    variance *= 2.0 * n * (n - 4.0) * (n - 5.0) / ((n - 1.0) * (n - 2.0) * (n - 3.0))
    return mean, variance


def _prod_without(v: np.ndarray, *skip: int) -> float:
    return float(np.prod(np.delete(v, skip)))


def _gamma_mean(e0: np.ndarray) -> float:
    d = e0.size
    mean = 1.0 + (d - 1.0) * float(np.prod(e0))
    mean -= sum(_prod_without(e0, a) for a in range(d))
    return float(mean)


def _gamma_variance(e0: np.ndarray, e1: np.ndarray, e2: np.ndarray, n: int) -> float:
    d = e0.size
    sq = e0**2
    v = (
        float(np.prod(e1))
        + (d - 1.0) ** 2 * float(np.prod(sq))
        + 2.0 * (d - 1.0) * float(np.prod(e2))
    )
    for a in range(d):
        v += e1[a] * _prod_without(sq, a)
        v -= 2.0 * e1[a] * _prod_without(e2, a)
        v -= 2.0 * (d - 1.0) * e2[a] * _prod_without(sq, a)
        for b in range(d):
            if b != a:
                v += e2[a] * e2[b] * _prod_without(sq, a, b)
    # 2 * [(n - 2d)! ]^2 / (n! (n - 4d + 2)!) * [...] n^2, as a product so
    # that it neither overflows nor loses digits.
    scale = 2.0 * n**2
    for k in range(2 * d):
        scale /= n - k
    for k in range(2 * d - 2):
        scale *= n - 2 * d - k
    return float(scale * v)


# --------------------------------------------------------------------- #
#  Kernel conditional independence (Zhang et al. 2011)
# --------------------------------------------------------------------- #


def _empirical_width(n: int, conditional: bool) -> float:
    """Kernel width for standardised data, by sample size (authors' code)."""
    small, mid, large = (1.2, 0.7, 0.4) if conditional else (0.8, 0.5, 0.3)
    return small if n < 200 else mid if n < 1200 else large


def _gaussian(X: np.ndarray, precision: float) -> np.ndarray:
    return np.asarray(np.exp(-0.5 * precision * squared_distances(X)))


def _precision(X: np.ndarray, width: Width, empirical: float) -> float:
    """Inverse squared width: the empirical rule, twice the squared median
    distance, or the number passed."""
    if width == "empirical":
        return empirical
    if width == "median":
        D2 = squared_distances(X)
        upper = np.sqrt(D2[D2 > 0])
        if not upper.size:
            raise DataInsufficient(
                "kci_test: every row of a variable is identical.",
                recovery_hint="Drop the constant column.",
            )
        return float(1.0 / (2.0 * np.median(upper) ** 2))
    return float(1.0 / float(width) ** 2)


def gamma_pvalue(statistic: float, mean: float, variance: float) -> float:
    """Upper tail of the gamma law with the given two moments."""
    if not variance > 0 or not mean > 0:
        return 1.0
    return float(stats.gamma.sf(statistic, mean**2 / variance, scale=variance / mean))


def _mixture_pvalue(
    statistic: float, weights: np.ndarray, n_null: int, rng: np.random.Generator
) -> float:
    """Simulated upper tail of ``sum w_k z_k^2``; weights below 1e-6 of the
    largest are dropped, their sum enters as its expectation."""
    weights = weights[weights > 0]
    keep = weights > 1e-6 * weights.max(initial=0.0)
    rest = float(weights[~keep].sum())
    draws = np.full(n_null, rest)
    main = weights[keep]
    for start in range(0, main.size, 2000):
        block = main[start : start + 2000]
        draws += rng.chisquare(1, size=(n_null, block.size)) @ block
    return float((1 + np.sum(draws >= statistic)) / (n_null + 1))


def _eigenvalues(K: np.ndarray) -> np.ndarray:
    return np.clip(np.linalg.eigvalsh(0.5 * (K + K.T)), 0.0, None)


def kci_marginal(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    width: Width = "empirical",
    method: str = "gamma",
    n_null: int = 5000,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, float]:
    """Statistic ``tr(Kx Ky)`` of the centred kernels and its p-value."""
    n = X.shape[0]
    kernels = []
    for V in (standardize(X), standardize(Y)):
        rule = V.shape[1] / _empirical_width(n, False) ** 2
        kernels.append(center(_gaussian(V, _precision(V, width, rule))))
    Kx, Ky = kernels
    stat = float(np.sum(Kx * Ky))
    if method == "gamma":
        mean = float(np.trace(Kx) * np.trace(Ky)) / n
        variance = 2.0 * float(np.sum(Kx**2) * np.sum(Ky**2)) / n**2
        return stat, gamma_pvalue(stat, mean, variance)
    weights = np.outer(_eigenvalues(Kx), _eigenvalues(Ky)).ravel() / n
    assert rng is not None
    return stat, _mixture_pvalue(stat, weights, n_null, rng)


def ridge_annihilator(K: np.ndarray, ridge: float) -> np.ndarray:
    """``ridge * (K + ridge I)^{-1}``: residual maker of a kernel ridge fit."""
    A = K.copy()
    A[np.diag_indices_from(A)] += ridge
    c = linalg.cho_factor(A, lower=True, check_finite=False)
    R = ridge * linalg.cho_solve(c, np.eye(A.shape[0]), check_finite=False)
    return np.asarray(0.5 * (R + R.T))


class KernelCITest:
    """``p(x, y, S)`` on the columns of one matrix, remembering the kernels.

    A PC search asks for many tests with the same conditioning set, whose
    residual maker is the costly part; the last few are kept.
    """

    def __init__(
        self,
        X: np.ndarray,
        *,
        width: Width = "empirical",
        method: str = "gamma",
        n_null: int = 5000,
        seed: Optional[int] = 0,
    ) -> None:
        self.Z = standardize(X)
        self.n = X.shape[0]
        self.width = width
        self.method = method
        self.n_null = n_null
        self.seed = seed
        self._annihilators: Dict[Tuple[int, ...], np.ndarray] = {}

    def _rng(self) -> np.random.Generator:
        return np.random.default_rng(self.seed)

    def _annihilator(self, S: Tuple[int, ...]) -> np.ndarray:
        hit = self._annihilators.get(S)
        if hit is not None:
            return hit
        V = self.Z[:, S]
        rule = 1.0 / (_empirical_width(self.n, True) ** 2 * len(S))
        R = ridge_annihilator(
            center(_gaussian(V, _precision(V, self.width, rule))), RIDGE
        )
        if len(self._annihilators) >= 4:
            self._annihilators.pop(next(iter(self._annihilators)))
        self._annihilators[S] = R
        return R

    def statistic(
        self, x: Sequence[int], y: Sequence[int], S: Sequence[int]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """The two residual kernels ``R Kx R`` (with ``x`` joined by half
        the conditioning set) and ``R Ky R``."""
        cond = tuple(sorted(int(s) for s in S))
        rule = 1.0 / (_empirical_width(self.n, True) ** 2 * len(cond))
        R = self._annihilator(cond)
        V = np.hstack([self.Z[:, list(x)], 0.5 * self.Z[:, cond]])
        U = self.Z[:, list(y)]
        Kx = center(_gaussian(V, _precision(V, self.width, rule)))
        Ky = center(_gaussian(U, _precision(U, self.width, rule)))
        return R @ Kx @ R, R @ Ky @ R

    def test(
        self, x: Sequence[int], y: Sequence[int], S: Sequence[int]
    ) -> Tuple[float, float]:
        """Statistic and p-value of ``x _||_ y | S``."""
        if not len(S):
            return kci_marginal(
                self.Z[:, list(x)],
                self.Z[:, list(y)],
                width=self.width,
                method=self.method,
                n_null=self.n_null,
                rng=self._rng(),
            )
        Kx, Ky = self.statistic(x, y, S)
        # The null law is sum_k l_k z_k^2 with l_k the eigenvalues of
        # w w', w_t the products of the scaled eigenvectors of the two
        # kernels at row t. w w' is their elementwise product, so its trace
        # and its squared norm need no eigendecomposition.
        W = Kx * Ky
        stat = float(W.sum())
        if self.method == "gamma":
            return stat, gamma_pvalue(
                stat, float(np.trace(W)), 2.0 * float(np.sum(W**2))
            )
        return stat, _mixture_pvalue(stat, _eigenvalues(W), self.n_null, self._rng())

    def pvalue(self, x: int, y: int, S: Sequence[int]) -> float:
        return self.test([x], [y], list(S))[1]


_OPTIONS: Dict[str, Callable[[object], bool]] = {
    "width": lambda v: v in ("empirical", "median")
    or (isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0),
    "method": lambda v: v in ("gamma", "spectral"),
    "n_null": lambda v: isinstance(v, (int, np.integer)) and int(v) >= 100,
    "seed": lambda v: v is None or isinstance(v, (int, np.integer)),
}


def check_kci_options(options: Dict[str, object], function: str) -> Dict[str, object]:
    """Validated copy of the options of the kernel test."""
    allowed: List[str] = list(_OPTIONS)
    for name, value in options.items():
        if name not in _OPTIONS or not _OPTIONS[name](value):
            raise MethodIncompatibility(
                f"{function}: option {name}={value!r} of the kernel test is "
                "not valid.",
                recovery_hint=(
                    "Options: width='empirical' | 'median' | a positive "
                    "number, method='gamma' | 'spectral', n_null (an integer "
                    "of at least 100), seed."
                ),
                diagnostics={"option": name, "allowed": allowed},
            )
    return dict(options)
