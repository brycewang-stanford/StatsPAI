"""MR-Clust: clustered causal effects via a finite mixture on Wald ratios.

Reference
---------
Foley, C.N., Mason, A.M., Kirk, P.D.W. & Burgess, S. (2021).
"MR-Clust: clustering of genetic variants in Mendelian randomization
with similar causal estimates." *Bioinformatics*, 37(4), 531-541.
doi:10.1093/bioinformatics/btaa778.

The default model is the authors' one (paper Eq. 9 and the R package
``mrclust`` 0.1.0, github.com/cnfoley/mrclust, run as a black box for
the parity fixtures): a null component at zero, K substantive normal
components and a 'junk' component, a location-scale t-distribution with
four degrees of freedom.  ``junk=False`` keeps the mixture without the
junk component that ``sp.mr_clust`` fitted before 1.62.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from ..._deferred import stats
from ..._result_serialize import ResultProtocolMixin
from ...exceptions import MethodIncompatibility
from ._common import as_float_arrays, harmonize_signs, require_valid_summary

__all__ = ["MRClustResult", "mr_clust"]

# mrclust 0.1.0 defaults (``mr_clust_em``): at least ten substantive
# clusters are searched, then the search stops once the BIC has risen
# over the last five increases in K.
_MIN_CLUST_SEARCH = 10
_STOP_BIC_ITER = 5
_JUNK_DF = 4.0


@dataclass
class MRClustResult(ResultProtocolMixin):
    """Output of :func:`mr_clust`.

    Attributes
    ----------
    cluster_estimates : pd.DataFrame
        One row per mixture component, columns ``[cluster, estimate, se,
        ci_lower, ci_upper, weight, n_snps]``.  Cluster 0 is the 'null'
        component at θ=0 when ``include_null=True``.  Under the default
        model (``junk=True``) the table also has the columns
        ``component`` ('null' / 'substantive' / 'junk') and
        ``member_mean`` (the responsibility-weighted IVW mean of the
        ratio estimates, the 'cluster_mean' that mrclust reports for
        every component), substantive clusters are sorted by estimate,
        and the last row is the junk component (estimate and SE are NaN:
        it has no causal mean).
    assignments : np.ndarray
        Integer cluster id for each SNP (largest allocation probability).
    responsibilities : np.ndarray
        (n_snps, n_components) matrix of allocation probabilities; the
        columns follow the rows of ``cluster_estimates``.
    K : int
        Selected number of clusters, including the null cluster and
        excluding the junk component.
    bic : dict
        BIC per K tried; keys are ints (same counting as ``K``).
    loglik : float
        Final log-likelihood at the selected K.
    wald_ratios : np.ndarray
        Per-SNP Wald ratio (β_y / β_x).
    wald_se : np.ndarray
        Per-SNP Wald-ratio first-order SE.
    n_snps : int
    junk : bool
        Whether the junk component is in the model.
    junk_sd : float or None
        Scale of the junk t-distribution (None when ``junk=False``).
    loglik_by_K : dict
        Maximised log-likelihood per K tried.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> rng = np.random.default_rng(8)
    >>> bx = rng.uniform(0.1, 0.5, 25)
    >>> sx = rng.uniform(0.02, 0.05, 25)
    >>> sy = rng.uniform(0.02, 0.05, 25)
    >>> by = 0.3 * bx + rng.normal(0, sy)
    >>> res = sp.mr_clust(bx, by, sx, sy)
    >>> type(res).__name__
    'MRClustResult'
    >>> res.n_snps
    25
    >>> bool(len(res.assignments) == 25)
    True
    """

    cluster_estimates: pd.DataFrame
    assignments: np.ndarray
    responsibilities: np.ndarray
    K: int
    bic: dict
    loglik: float
    wald_ratios: np.ndarray
    wald_se: np.ndarray
    n_snps: int
    junk: bool = False
    junk_sd: Optional[float] = None
    loglik_by_K: dict = field(default_factory=dict)

    def summary(self) -> str:
        model = (
            "null + substantive + junk (t, 4 df) components"
            if self.junk
            else "null + substantive components, no junk component"
        )
        lines = [
            "MR-Clust (clustered causal effects)",
            "=" * 62,
            f"  n SNPs : {self.n_snps}",
            f"  Mixture: {model}",
        ]
        if self.junk:
            lines.append(f"  Junk scale (t, 4 df): {self.junk_sd:.4f}")
        lines += [
            f"  Selected K (incl. null): {self.K}",
            f"  Log-likelihood: {self.loglik:.3f}",
            "",
            "BIC by K:",
        ]
        for k in sorted(self.bic):
            mark = "  <-- selected" if k == self.K else ""
            lines.append(f"  K={k}: {self.bic[k]:.3f}{mark}")
        lines.append("")
        lines.append("Cluster estimates:")
        lines.append(self.cluster_estimates.to_string(index=False, float_format="%.4f"))
        return "\n".join(lines)


def _em_gaussian_mixture(
    r: np.ndarray,
    tau: np.ndarray,
    K: int,
    *,
    include_null: bool = True,
    max_iter: int = 200,
    tol: float = 1e-6,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """EM for finite-Gaussian mixture with *SNP-specific* measurement SE.

    The model of ``junk=False`` (sp.mr_clust before 1.62, kept as is).

    Model:  r_i | z_i=k  ~  N(theta_k, tau_i^2)
    Component 0 is fixed at theta_0 = 0 when include_null=True
    (Foley et al. 2021 — the 'null cluster' represents SNPs with no
    causal effect on the outcome once the exposure is adjusted away).

    Returns (theta, pi, responsibilities, loglik).
    """
    rng = np.random.default_rng(seed)
    n = len(r)

    if K == 1:
        theta_init = np.array([0.0]) if include_null else np.array([np.median(r)])
    else:
        qs = np.linspace(0.1, 0.9, K)
        theta_init = np.quantile(r, qs)
        if include_null:
            theta_init[0] = 0.0
    theta = theta_init.astype(float)
    pi = np.full(K, 1.0 / K)

    prev_loglik = -np.inf
    resp = np.zeros((n, K))
    for _ in range(max_iter):
        # E-step
        log_comp = np.empty((n, K))
        for k in range(K):
            log_comp[:, k] = (
                np.log(pi[k] + 1e-300)
                - 0.5 * np.log(2 * np.pi * tau**2)
                - 0.5 * ((r - theta[k]) / tau) ** 2
            )
        log_row_max = np.max(log_comp, axis=1, keepdims=True)
        log_norm = log_row_max.squeeze() + np.log(
            np.sum(np.exp(log_comp - log_row_max), axis=1)
        )
        resp = np.exp(log_comp - log_norm[:, None])

        loglik = float(np.sum(log_norm))

        # M-step
        Nk = resp.sum(axis=0)
        pi = Nk / n

        for k in range(K):
            if include_null and k == 0:
                theta[k] = 0.0
            else:
                w = resp[:, k] / tau**2
                if w.sum() <= 1e-300:
                    theta[k] = rng.normal(0, 0.1)  # reseed empty cluster
                else:
                    theta[k] = float(np.sum(w * r) / np.sum(w))

        if abs(loglik - prev_loglik) < tol:
            break
        prev_loglik = loglik

    return theta, pi, resp, prev_loglik


# --------------------------------------------------------------------- #
#  The mrclust model: null + K substantive + junk
# --------------------------------------------------------------------- #


def _default_junk_sd(r: np.ndarray, tau: np.ndarray) -> float:
    """Scale of the junk t-distribution used by mrclust 0.1.0 by default.

    ``max(r) - min(r) + tau[j*]`` with ``j* = argmax_j (|r_j| + tau_j)``.
    Not documented by the package (the paper's Eq. 8 reads
    ``|max - min| + 2 * max(tau)``, which the package uses only when the
    same value is passed as ``junk_sd``); identified from
    ``mrclust::mr_clust_em`` as a black box by perturbing one ratio
    estimate or one SE at a time (the BIC of the null + junk model moves
    by exactly the range and by ``tau[j*]``, and by nothing else), see
    ``tests/reference_parity/_fixtures/_generate_mr_clust_R.R``.
    """
    j_star = int(np.argmax(np.abs(r) + tau))
    return float(np.max(r) - np.min(r) + tau[j_star])


def _kmeans_1d(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Lloyd's k-means on a line from a k-means++ seeding; labels."""
    c = np.empty(k)
    c[0] = x[rng.integers(x.size)]
    for j in range(1, k):  # k-means++ seeding
        d2 = np.min((x[:, None] - c[None, :j]) ** 2, axis=1)
        total = d2.sum()
        c[j] = (
            x[rng.choice(x.size, p=d2 / total)]
            if total > 0
            else x[rng.integers(x.size)]
        )
    labels = np.argmin(np.abs(x[:, None] - c[None, :]), axis=1)
    for _ in range(100):
        for j in range(k):
            members = x[labels == j]
            if members.size:
                c[j] = members.mean()
        new = np.argmin(np.abs(x[:, None] - c[None, :]), axis=1)
        if np.array_equal(new, labels):
            break
        labels = new
    return np.asarray(labels)


def _starts(
    r: np.ndarray,
    s: int,
    include_null: bool,
    n_starts: int,
    rng: np.random.Generator,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Initial (means, proportions) pairs, paper Section 3.2.1.

    Means from a k-means of the ratio estimates (random distinct data
    points as initial centres; with one cluster this is the mean of all
    ratio estimates); null and junk proportions drawn from U(0.05, 0.4);
    the substantive proportions are the k-means shares times what is
    left.  Proportions are ordered ``[null?, substantive..., junk]``.
    """
    out = []
    n = len(r)
    for _ in range(max(n_starts, 1)):
        if s:
            labels = _kmeans_1d(r, s, rng)
            means = np.array(
                [
                    r[labels == j].mean() if np.any(labels == j) else r.mean()
                    for j in range(s)
                ]
            )
            shares = np.bincount(labels, minlength=s) / n
        else:
            means, shares = np.empty(0), np.empty(0)
        p_null, p_junk = rng.uniform(0.05, 0.4, 2)
        if not include_null:
            p_null = 0.0
        if s == 0:
            pis = (
                np.array([p_null, p_junk]) / (p_null + p_junk)
                if include_null
                else np.ones(1)
            )
        else:
            rest = 1.0 - p_null - p_junk
            pis = np.concatenate(
                [[p_null] if include_null else [], shares * rest, [p_junk]]
            )
        out.append((means.astype(float), pis.astype(float)))
    return out


def _split_starts(
    r: np.ndarray,
    prev: tuple,
    include_null: bool,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Starts for K from the best fit at K - 1: split one component.

    Random k-means starts rarely split a large cluster in two, which is
    where the maximum at K often is.  For every component of the K - 1
    fit with two or more members, the members' ratio estimates are cut
    at their median: a substantive cluster is replaced by the means of
    the two halves; the null and junk components give half their weight
    to a new cluster at the mean of all their members, of the lower half
    or of the upper half (three starts).  These
    starts only add candidates; the best log-likelihood is kept.
    """
    means, pis, logf, _ = prev
    n0 = int(include_null)
    m = means.size
    with np.errstate(divide="ignore"):
        joint = logf + np.log(pis)[None, :]
    lab = np.argmax(joint, axis=1)
    out = []
    for c in range(len(pis)):
        x = np.sort(r[lab == c])
        # the component that is split needs weight; another one may have none
        # (a junk share that EM drove to exactly 0 on one platform and to
        # 1e-38 on another must not decide whether K is tried from a split)
        if x.size < 2 or not pis[c] > 0:
            continue
        half = x.size // 2
        if n0 <= c < n0 + m:
            j = c - n0
            new_means = np.concatenate(
                [np.delete(means, j), [x[:half].mean(), x[half:].mean()]]
            )
            sub = np.delete(pis[n0 : n0 + m], j)
            sub = np.concatenate([sub, [pis[c] / 2, pis[c] / 2]])
            new_pis = np.concatenate([pis[:n0], sub, pis[-1:]])
            cands = [(new_means, new_pis)]
        else:
            moved = pis.copy()
            moved[c] /= 2
            new_pis = np.concatenate([moved[: n0 + m], [pis[c] / 2], moved[-1:]])
            cands = [
                (np.concatenate([means, [part.mean()]]), new_pis)
                for part in (x, x[:half], x[half:])
            ]
        for new_means, new_pis in cands:
            out.append((new_means, new_pis / new_pis.sum()))
    return out


def _mixture_logdens(
    r: np.ndarray,
    tau: np.ndarray,
    means: np.ndarray,
    include_null: bool,
    log_junk: np.ndarray,
) -> np.ndarray:
    """(n, C) log component densities, columns [null?, subst..., junk]."""
    cols = []
    if include_null:
        cols.append(stats.norm.logpdf(r, 0.0, tau)[:, None])
    if means.size:
        cols.append(stats.norm.logpdf(r[:, None], means[None, :], tau[:, None]))
    cols.append(log_junk[:, None])
    return np.concatenate(cols, axis=1)


def _em_junk_mixture(
    r: np.ndarray,
    tau: np.ndarray,
    means: np.ndarray,
    pis: np.ndarray,
    *,
    include_null: bool,
    log_junk: np.ndarray,
    max_iter: int,
    tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """EM of paper Eqs. 12-14 and 17 from one start, SQUAREM-accelerated.

    One EM map is the E-step (responsibilities) followed by the M-step
    (proportions = mean responsibilities, means = responsibility-weighted
    IVW).  Clusters that overlap the null cluster make plain EM converge
    sublinearly; the squared extrapolation (SQUAREM, scheme S3) of
    Varadhan, R. & Roland, C. (2008), "Simple and globally convergent
    methods for accelerating the convergence of any EM algorithm",
    *Scandinavian Journal of Statistics* 35(2), 335-353,
    doi:10.1111/j.1467-9469.2007.00585.x, reaches the same fixed point in far fewer maps and falls
    back to the plain EM step whenever the extrapolated point leaves the
    simplex or lowers the log-likelihood, so the log-likelihood never
    decreases.  Stops when it changes by less than ``tol`` between two
    iterations (mrclust's rule).  Returns ``(means, pis, log component
    densities, loglik)`` at the returned parameters.
    """
    prec = 1.0 / tau**2
    n0 = int(include_null)
    m = means.size

    def loglik_of(mu: Any, p: Any) -> Tuple[Any, Any, Any, float]:
        logf = _mixture_logdens(r, tau, mu, include_null, log_junk)
        joint = logf + np.log(p)[None, :]
        log_p = logsumexp(joint, axis=1)
        return logf, joint, log_p, float(log_p.sum())

    def em_map(mu: Any, p: Any) -> Tuple[Any, Any, float]:
        _, joint, log_p, ll = loglik_of(mu, p)
        resp = np.exp(joint - log_p[:, None])
        p_new = resp.mean(axis=0)
        mu_new = mu.copy()
        if m:
            w = resp[:, n0 : n0 + m] * prec[:, None]
            ws = w.sum(axis=0)
            live = ws > 0
            mu_new[live] = (w[:, live] * r[:, None]).sum(axis=0) / ws[live]
        return mu_new, p_new, ll

    mu, p = means.astype(float).copy(), pis.astype(float).copy()
    prev = -np.inf
    with np.errstate(divide="ignore", invalid="ignore"):
        for _ in range(max_iter):
            mu1, p1, ll = em_map(mu, p)
            if abs(ll - prev) < tol:
                break
            prev = ll
            mu2, p2, _ll1 = em_map(mu1, p1)
            x0 = np.concatenate([mu, p])
            d1 = np.concatenate([mu1, p1]) - x0
            d2 = np.concatenate([mu2, p2]) - np.concatenate([mu1, p1])
            v = d2 - d1
            nv = float(np.sqrt(v @ v))
            accepted = False
            if nv > 0:
                alpha = -min(float(np.sqrt(d1 @ d1)) / nv, 1e8)
                if alpha < -1:
                    x = x0 - 2 * alpha * d1 + alpha**2 * v
                    mu_x, p_x = x[:m], x[m:]
                    if np.all(p_x >= 0) and np.all(np.isfinite(x)):
                        p_x = p_x / p_x.sum()
                        mu_s, p_s, ll_x = em_map(mu_x, p_x)
                        if np.isfinite(ll_x) and ll_x >= _ll1:
                            mu, p = mu_s, p_s
                            accepted = True
            if not accepted:
                mu, p = mu2, p2
        logf, _, _, ll = loglik_of(mu, p)
    return mu, p, logf, ll


def _fit_junk_model(
    r: np.ndarray,
    tau: np.ndarray,
    *,
    K_range: Optional[Tuple[int, int]],
    include_null: bool,
    junk_sd: float,
    n_starts: int,
    seed: int,
    max_iter: int,
    tol: float,
) -> tuple[dict, dict, dict]:
    """Fit the null + substantive + junk mixture over the K path."""
    n = len(r)
    log_junk = stats.t.logpdf(r / junk_sd, _JUNK_DF) - np.log(junk_sd)
    rng = np.random.default_rng(seed)
    n0 = int(include_null)

    def fit_one(K: int, prev: Any) -> Tuple[Any, float]:
        s = K - n0
        best: Optional[Tuple[Any, Any, Any, float]] = None
        starts = _starts(r, s, include_null, n_starts, rng)
        if prev is not None:
            starts += _split_starts(r, prev, include_null)
        for means, pis in starts:
            out = _em_junk_mixture(
                r,
                tau,
                means,
                pis,
                include_null=include_null,
                log_junk=log_junk,
                max_iter=max_iter,
                tol=tol,
            )
            if best is None or out[3] > best[3]:
                best = out
        assert best is not None  # _starts always yields a start
        n_free = s + (s + n0 + 1 - 1)
        return best, -2.0 * best[3] + n_free * np.log(n)

    fits: dict = {}
    bic: dict = {}
    ll: dict = {}
    if K_range is not None:
        ks = range(K_range[0], K_range[1] + 1)
        for K in ks:
            fits[K], bic[K] = fit_one(K, fits.get(K - 1))
            ll[K] = fits[K][3]
        return fits, bic, ll
    # mrclust's search: substantive clusters 0 (1 without a null
    # component) up to at least ten, then on until the BIC has risen
    # over the last five increases in K, never beyond one per variant.
    K = 1
    while True:
        fits[K], bic[K] = fit_one(K, fits.get(K - 1))
        ll[K] = fits[K][3]
        s = K - n0
        if s >= n:
            break
        if s >= _MIN_CLUST_SEARCH:
            last = [bic[k] for k in range(K - _STOP_BIC_ITER, K + 1)]
            if all(b1 > b0 for b0, b1 in zip(last[:-1], last[1:])):
                break
        K += 1
    return fits, bic, ll


def mr_clust(
    beta_exposure: np.ndarray,
    beta_outcome: np.ndarray,
    se_exposure: np.ndarray,
    se_outcome: np.ndarray,
    *,
    K_range: Optional[Tuple[int, int]] = None,
    include_null: bool = True,
    junk: bool = True,
    junk_sd: Optional[float] = None,
    n_starts: int = 10,
    alpha: float = 0.05,
    seed: int = 0,
    max_iter: Optional[int] = None,
    tol: Optional[float] = None,
) -> MRClustResult:
    """Clustered Mendelian randomization: a mixture model on Wald ratios.

    Implements MR-Clust (Foley, Mason, Kirk & Burgess 2021,
    *Bioinformatics* 37(4)).  Each variant's ratio estimate belongs to a
    null cluster at zero, to one of K substantive clusters, or to a
    'junk' component that absorbs variants fitting no cluster.  Cluster
    means are distinct causal-effect estimates; several non-null
    clusters are evidence of pathway-specific effects.

    Model
    -----
    With :math:`r_i = \\beta_{y,i} / \\beta_{x,i}` and the first-order
    SE :math:`\\tau_i = s_{y,i} / |\\beta_{x,i}|` (paper Eq. 9):

    .. math::

       p(r_i) = \\pi_0 \\phi(r_i; 0, \\tau_i^2)
       + \\sum_{k=1}^{K} \\pi_k \\phi(r_i; \\theta_k, \\tau_i^2)
       + \\pi_{K+1} \\, t_4(r_i / \\psi) / \\psi

    where :math:`t_4` is the Student-t density with four degrees of
    freedom centred at zero and :math:`\\psi` its scale.  Means and
    proportions are fitted by EM from several starts per K (the best
    log-likelihood is kept); K is chosen by BIC with
    :math:`2K + 1` free parameters.

    Parameters
    ----------
    beta_exposure, beta_outcome : ndarray
    se_exposure, se_outcome : ndarray
    K_range : (int, int), optional
        Inclusive range of K to try, counting the null cluster (when
        ``include_null``) and not the junk component; K=1 with
        ``include_null=True`` is "everything null (or junk)".  Default:
        with ``junk=True``, mrclust's search (substantive clusters from
        0 up to at least 10, continuing until the BIC has risen over the
        last five increases); with ``junk=False``, ``(1, 5)``.
    include_null : bool, default True
        If True the first cluster is fixed at 0 (null).
    junk : bool, default True
        Include the junk component, as the paper and the R package
        ``mrclust`` do.  ``junk=False`` fits the mixture without it,
        which is what ``sp.mr_clust`` fitted before 1.62.
    junk_sd : float, optional
        Scale :math:`\\psi` of the junk t-distribution.  Default:
        ``max(r) - min(r) + tau[j]`` with ``j`` the variant with the
        largest ``|r_j| + tau_j``, the value mrclust 0.1.0 uses when
        ``junk_sd`` is not given (the paper's Eq. 8 is
        ``max(r) - min(r) + 2 * max(tau)``; pass it here to fit that).
    n_starts : int, default 10
        EM starts per K under ``junk=True`` (paper Section 3.2.1: k-means
        means, null and junk proportions from U(0.05, 0.4); the first
        start is deterministic).
    alpha : float, default 0.05
        For per-cluster CIs.
    seed : int, default 0
        Seed of the EM starts.
    max_iter, tol : optional
        EM controls: stop when the log-likelihood changes by less than
        ``tol``.  Defaults 5000 and 1e-10 with ``junk=True``
        (mrclust uses 5000 and 1e-5), 200 and 1e-6 with ``junk=False``.

    Returns
    -------
    :class:`MRClustResult`

    Notes
    -----
    Parity with ``mrclust::mr_clust_em`` 0.1.0 (R, the authors' package;
    ``tests/reference_parity/test_mr_clust_mrclust_parity.py``): the
    likelihood, the default junk scale, the BIC and the EM fixed point
    are the same, so wherever both programs reach the same maximum the
    BIC agrees to 1e-8 and the cluster means, the null and junk
    'cluster_mean' values and the allocation probabilities agree to the
    precision mrclust prints.  mrclust keeps the best of six random
    k-means starts per K and can stop at a lower local maximum (with one
    substantive cluster all its starts begin at the mean of the ratio
    estimates); ``sp.mr_clust`` adds starts that split a component of
    the K - 1 fit and reaches an equal or higher likelihood at the K it
    selects, so on data where mrclust's search falls short the two can
    select a different K.  The K search stops on the BIC of the fitted
    model at each K; mrclust's stopping rule was observed to test the
    largest BIC among its starts.

    The per-cluster ``se`` (responsibility-weighted IVW SE,
    :math:`(\\sum_i r_{ik} / \\tau_i^2)^{-1/2}`) and the CIs built from
    it are not reported by mrclust; they ignore the uncertainty in the
    allocations.

    References
    ----------
    foley2021mrclust

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> rng = np.random.default_rng(8)
    >>> bx = rng.uniform(0.1, 0.5, 25)
    >>> sx = rng.uniform(0.02, 0.05, 25)
    >>> sy = rng.uniform(0.02, 0.05, 25)
    >>> by = 0.3 * bx + rng.normal(0, sy)
    >>> res = sp.mr_clust(bx, by, sx, sy, K_range=(1, 4))
    >>> type(res).__name__
    'MRClustResult'
    >>> res.n_snps
    25
    """
    bx, by, sx, sy = as_float_arrays(
        beta_exposure, beta_outcome, se_exposure, se_outcome
    )
    require_valid_summary(
        bx, by, sx, sy, function="sp.mr_clust", positive_sx=False, nonzero_bx=True
    )
    bx, by = harmonize_signs(bx, by)

    if K_range is None and not junk:
        K_range = (1, 5)
    if K_range is not None and (K_range[0] < 1 or K_range[1] < K_range[0]):
        raise MethodIncompatibility(
            f"invalid K_range {K_range}",
            recovery_hint="Pass (K_min, K_max) with 1 <= K_min <= K_max.",
        )
    if n_starts < 1:
        raise MethodIncompatibility(
            f"n_starts must be at least 1; got {n_starts}",
            recovery_hint="Use n_starts=10 (the default) or more.",
        )
    if junk_sd is not None and not (np.isfinite(junk_sd) and junk_sd > 0):
        raise MethodIncompatibility(
            f"junk_sd must be a positive number; got {junk_sd}",
            recovery_hint="Leave junk_sd=None for mrclust's default scale.",
        )

    r = by / bx
    tau = sy / np.abs(bx)  # first-order Wald SE
    n = len(r)
    z_crit = stats.norm.ppf(1 - alpha / 2)

    if not junk:
        return _fit_without_junk(
            r,
            tau,
            K_range=K_range if K_range is not None else (1, 5),
            include_null=include_null,
            z_crit=z_crit,
            seed=seed,
            max_iter=200 if max_iter is None else max_iter,
            tol=1e-6 if tol is None else tol,
        )

    psi = _default_junk_sd(r, tau) if junk_sd is None else float(junk_sd)
    fits, bic_table, ll_table = _fit_junk_model(
        r,
        tau,
        K_range=K_range,
        include_null=include_null,
        junk_sd=psi,
        n_starts=n_starts,
        seed=seed,
        max_iter=5000 if max_iter is None else max_iter,
        tol=1e-10 if tol is None else tol,
    )
    K_best = int(min(bic_table, key=lambda k: bic_table[k]))
    means, pis, logf, loglik = fits[K_best]

    # order substantive clusters by their mean (labels are arbitrary)
    n0 = int(include_null)
    order = np.argsort(means, kind="stable")
    cols = list(range(n0)) + [n0 + j for j in order] + [n0 + means.size]
    means = means[order]
    pis = pis[cols]
    logf = logf[:, cols]
    with np.errstate(divide="ignore"):
        joint = logf + np.log(pis)[None, :]
    log_p = logsumexp(joint, axis=1)
    resp = np.exp(joint - log_p[:, None])
    assignments = np.argmax(resp, axis=1)

    # responsibility-weighted IVW mean of each component; pi_k cancels,
    # so it is defined even when a proportion has reached zero
    logw = logf - log_p[:, None] - 2.0 * np.log(tau)[:, None]
    logw -= logw.max(axis=0, keepdims=True)
    w = np.exp(logw)
    member_mean = (w * r[:, None]).sum(axis=0) / w.sum(axis=0)

    rows = []
    n_comp = len(cols)
    for c in range(n_comp):
        if include_null and c == 0:
            kind, est = "null", 0.0
        elif c == n_comp - 1:
            kind, est = "junk", np.nan
        else:
            kind, est = "substantive", float(means[c - n0])
        if kind == "substantive":
            wsum = float(np.sum(resp[:, c] / tau**2))
            se_c = float(np.sqrt(1.0 / wsum)) if wsum > 0 else np.inf
        else:
            se_c = np.nan
        rows.append(
            {
                "cluster": c,
                "component": kind,
                "estimate": est,
                "se": se_c,
                "ci_lower": est - z_crit * se_c,
                "ci_upper": est + z_crit * se_c,
                "weight": float(pis[c]),
                "member_mean": float(member_mean[c]),
                "n_snps": int((assignments == c).sum()),
            }
        )

    return MRClustResult(
        cluster_estimates=pd.DataFrame(rows),
        assignments=assignments,
        responsibilities=resp,
        K=K_best,
        bic={int(k): float(v) for k, v in bic_table.items()},
        loglik=float(loglik),
        wald_ratios=r,
        wald_se=tau,
        n_snps=n,
        junk=True,
        junk_sd=psi,
        loglik_by_K={int(k): float(v) for k, v in ll_table.items()},
    )


def _fit_without_junk(
    r: np.ndarray,
    tau: np.ndarray,
    *,
    K_range: Tuple[int, int],
    include_null: bool,
    z_crit: float,
    seed: int,
    max_iter: int,
    tol: float,
) -> MRClustResult:
    """The mixture without a junk component (``junk=False``)."""
    n = len(r)
    bic_table = {}
    fits = {}
    for K in range(K_range[0], K_range[1] + 1):
        theta, pi, resp, loglik = _em_gaussian_mixture(
            r,
            tau,
            K,
            include_null=include_null,
            max_iter=max_iter,
            tol=tol,
            seed=seed,
        )
        n_free = (K - 1) + (K - int(include_null))
        n_free = max(n_free, 0)
        bic = -2.0 * loglik + n_free * np.log(n)
        bic_table[K] = float(bic)
        fits[K] = (theta, pi, resp, loglik)

    K_best = int(min(bic_table, key=lambda k: bic_table[k]))
    theta, pi, resp, loglik = fits[K_best]

    assignments = np.argmax(resp, axis=1)

    rows = []
    for k in range(K_best):
        w_k = resp[:, k] / tau**2
        if w_k.sum() <= 1e-300:
            se_k = np.inf
        else:
            se_k = float(np.sqrt(1.0 / w_k.sum()))
        rows.append(
            {
                "cluster": k,
                "estimate": float(theta[k]),
                "se": se_k,
                "ci_lower": float(theta[k] - z_crit * se_k),
                "ci_upper": float(theta[k] + z_crit * se_k),
                "weight": float(pi[k]),
                "n_snps": int((assignments == k).sum()),
            }
        )
    cluster_df = pd.DataFrame(rows)

    return MRClustResult(
        cluster_estimates=cluster_df,
        assignments=assignments,
        responsibilities=resp,
        K=K_best,
        bic=bic_table,
        loglik=float(loglik),
        wald_ratios=r,
        wald_se=tau,
        n_snps=n,
    )
