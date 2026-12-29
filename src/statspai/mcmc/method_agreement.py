"""Bayesian comparison of two measurement methods:
``sp.bayes_method_comparison``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._input_validation import check_columns, require_finite
from ..core._linalg import lstsq as _lstsq
from ..exceptions import DataInsufficient, MethodIncompatibility
from ..output._lineage import records_provenance
from ._assemble import assemble
from ._chains import ChainRun
from ._core import check_mcmc_args, rinvgamma, rinvwishart, rmvnorm_prec
from ._gibbs import run_sampler
from .regress import BayesRegressResult

_FN = "sp.bayes_method_comparison"


@dataclass
class BayesMethodComparisonResult(BayesRegressResult):
    """Posterior of a method comparison fitted by
    :func:`bayes_method_comparison`.

    Everything of :class:`BayesRegressResult`. Parameters: ``intercept`` and
    ``slope`` of the second method on the true value, ``mean_true`` and
    ``sd_true`` of the true values, ``sd_subject`` of the subject-specific
    bias, ``sd_reference`` and ``sd_method`` of the measurement errors and
    ``rho``, their correlation within a pair.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> v = np.repeat(rng.normal(10, 3, 30), 3)
    >>> d = pd.DataFrame({"id": np.repeat(np.arange(30), 3)})
    >>> d["old"] = v + rng.normal(size=90)
    >>> d["new"] = 1 + 0.9 * v + rng.normal(size=90)
    >>> fit = sp.bayes_method_comparison(d, "old", "new", id="id", draws=500,
    ...                                  burnin=200, seed=1)
    >>> isinstance(fit, sp.BayesMethodComparisonResult)
    True
    >>> fit.agreement([5, 10, 15]).shape
    (3, 6)
    """

    _citation_keys = ("carstensen2004comparing",)

    def agreement(
        self, values: Sequence[float], level: Optional[float] = None
    ) -> pd.DataFrame:
        """Bias and limits of agreement at given true values.

        Parameters
        ----------
        values : sequence of float
            True values, in the units of the reference method.
        level : float, optional
            Mass of the credible interval of the bias.

        Returns
        -------
        DataFrame
            ``bias``, the expected difference between one measurement by the
            second method and one by the reference, with its credible
            interval, and ``limit_lower`` and ``limit_upper``, the central
            95% of that difference for a new subject (posterior means).
        """
        d = self.draws
        lo = (1.0 - (self.level if level is None else float(level))) / 2.0
        var = (
            d["sd_subject"] ** 2
            + d["sd_method"] ** 2
            + d["sd_reference"] ** 2
            - 2 * d["rho"] * d["sd_method"] * d["sd_reference"]
        )
        half = 1.959963984540054 * np.sqrt(var)
        rows = []
        for v in np.atleast_1d(np.asarray(values, dtype=float)):
            b = d["intercept"] + (d["slope"] - 1.0) * v
            rows.append(
                (
                    v,
                    b.mean(),
                    b.quantile(lo),
                    b.quantile(1 - lo),
                    (b - half).mean(),
                    (b + half).mean(),
                )
            )
        return pd.DataFrame(
            rows,
            columns=["true", "bias", "lower", "upper", "limit_lower", "limit_upper"],
        )


class _Compare:
    """Gibbs sampler: (v_i, w_i) jointly given the rest, then the regression
    of the second method, the error covariance and the variances."""

    def __init__(
        self,
        M: np.ndarray,
        g: np.ndarray,
        prior: Dict[str, Any],
    ) -> None:
        self.M, self.g, self.pr = M, g, prior
        self.n = int(g.max()) + 1
        self.J = np.bincount(g).astype(float)
        self.sum = np.column_stack([np.bincount(g, M[:, j]) for j in range(2)])
        self.single = not prior["subject"]

    def start(self, rng: np.random.Generator, jitter: bool) -> Dict[str, Any]:
        v = self.sum[:, 0] / self.J
        s = float(np.var(v)) + 1e-12
        C = np.cov(self.M - (self.sum / self.J[:, None])[self.g], rowvar=False)
        C = C + 1e-3 * s * np.eye(2)
        if jitter:
            C = rinvwishart(rng, 20.0, 18.0 * C)
            v = v + rng.normal(0, 0.3 * np.sqrt(s), self.n)
        B = np.column_stack([np.ones(self.n), v])
        ab = _lstsq(B, self.sum[:, 1] / self.J, rcond=None)[0]
        return {
            "v": v,
            "w": np.zeros(self.n),
            "ab": ab,
            "mu": float(v.mean()),
            "tv": s,
            "tw": 0.1 * s,
            "S": C,
        }

    def step(
        self, rng: np.random.Generator, st: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], float]:
        pr, n, J, g, M = self.pr, self.n, self.J, self.g, self.M
        ab, mu, tv, tw, S = (st[k] for k in ("ab", "mu", "tv", "tw", "S"))
        Om = np.linalg.inv(S)
        a, b = float(ab[0]), float(ab[1])
        # true value v and subject bias w: the mean of (m1, m2) is
        # (0, a) + L (v, w) with L = [[1, 0], [b, 1]]
        L = np.array([[1.0, 0.0], [b, 1.0]])
        LO = L.T @ Om
        r = self.sum - J[:, None] * np.array([0.0, a])
        rhs = r @ LO.T
        rhs[:, 0] += mu / tv
        A = LO @ L
        p11 = J * A[0, 0] + 1.0 / tv
        if self.single:
            v = rhs[:, 0] / p11 + rng.standard_normal(n) / np.sqrt(p11)
            w = np.zeros(n)
        else:
            p12, p22 = J * A[0, 1], J * A[1, 1] + 1.0 / tw
            # w given v, v with w integrated out
            q = p11 - p12**2 / p22
            v = (rhs[:, 0] - p12 / p22 * rhs[:, 1]) / q
            v = v + rng.standard_normal(n) / np.sqrt(q)
            w = (rhs[:, 1] - p12 * v) / p22 + rng.standard_normal(n) / np.sqrt(p22)
        # (a, b) given the error of the first method, which is now known
        d1 = M[:, 0] - v[g]
        c = S[0, 1] / S[0, 0]
        s2 = S[1, 1] - c * S[0, 1]
        t = M[:, 1] - w[g] - c * d1
        D = np.column_stack([np.ones(len(t)), v[g]])
        P = D.T @ D / s2 + np.diag(1.0 / pr["ab_var"])
        ab, _ = rmvnorm_prec(rng, D.T @ t / s2 + pr["ab_mean"] / pr["ab_var"], P)
        # a shift of the subject biases against the intercept speeds up mixing
        if not self.single:
            q = n / tw + 1.0 / pr["ab_var"][0]
            h = (w.sum() / tw - (ab[0] - pr["ab_mean"][0]) / pr["ab_var"][0]) / q
            h += rng.standard_normal() / np.sqrt(q)
            w, ab = w - h, np.array([ab[0] + h, ab[1]])
        E = np.column_stack([d1, M[:, 1] - ab[0] - ab[1] * v[g] - w[g]])
        S = rinvwishart(rng, pr["nu"] + len(E), pr["S0"] + E.T @ E)
        q = n / tv + 1.0 / pr["mu_var"]
        mu = (v.sum() / tv + pr["mu_mean"] / pr["mu_var"]) / q
        mu = float(mu + rng.standard_normal() / np.sqrt(q))
        A0, B0 = pr["ig"]
        tv = rinvgamma(rng, A0 + 0.5 * n, B0 + 0.5 * float(((v - mu) ** 2).sum()))
        if not self.single:
            tw = rinvgamma(rng, A0 + 0.5 * n, B0 + 0.5 * float(w @ w))
        return {"v": v, "w": w, "ab": ab, "mu": mu, "tv": tv, "tw": tw, "S": S}, 1.0

    def row(self, st: Dict[str, Any], rng: np.random.Generator) -> np.ndarray:
        S = st["S"]
        sd = np.sqrt(np.diag(S))
        tail = [sd[0], sd[1], S[0, 1] / (sd[0] * sd[1])]
        mid = [] if self.single else [np.sqrt(st["tw"])]
        return np.array([*st["ab"], st["mu"], np.sqrt(st["tv"]), *mid, *tail])


@records_provenance(_FN, record_defaults=("seed",))
def bayes_method_comparison(
    data: pd.DataFrame,
    reference: str,
    method: str,
    id: str,
    subject_bias: bool = True,
    prior_mean: Any = (0.0, 0.0),
    prior_var: Any = (10000.0, 100.0),
    true_prior: Tuple[float, float] = (0.0, 10000.0),
    variance_prior: Tuple[float, float] = (0.001, 0.001),
    sigma_prior: Optional[Tuple[float, Any]] = None,
    draws: int = 10000,
    burnin: int = 2000,
    thin: int = 1,
    chains: int = 1,
    seed: Optional[int] = None,
    level: float = 0.95,
    continue_from: Optional[BayesMethodComparisonResult] = None,
    verbose: bool = False,
    keep_burnin: bool = False,
) -> BayesMethodComparisonResult:
    """Bayesian comparison of two methods that measure the same quantity.

    Subject ``i`` has a true value ``v_i`` and several pairs of measurements,

    ``reference_ij = v_i + d_ij`` and
    ``method_ij = intercept + slope v_i + w_i + e_ij``,

    where ``w_i`` is the bias of the second method for that subject and
    ``(d_ij, e_ij)`` are correlated errors. Both methods have error, so a
    regression of one on the other underestimates the slope.

    Parameters
    ----------
    data : DataFrame
        One row per pair of measurements. Rows with a missing value are
        dropped.
    reference : str
        Column of the method whose scale defines the true value.
    method : str
        Column of the method that is compared with it.
    id : str
        Subject. Replicate pairs of a subject identify the error variances.
    subject_bias : bool
        Include ``w_i``.
    prior_mean, prior_var : (float, float)
        Normal priors of the intercept and the slope.
    true_prior : (float, float)
        Mean and variance of the normal prior of the mean true value.
    variance_prior : (float, float)
        Shape and rate of the inverse gamma priors of the variances of
        ``v_i`` and ``w_i``.
    sigma_prior : (df, scale), optional
        ``InvWishart(df, scale)`` prior of the error covariance matrix.
        Default 3 degrees of freedom and 0.02 times the within-subject
        variances. The WinBUGS statement ``Omega ~ dwish(R, df)`` for the
        precision is ``(df, R)`` here.
    draws, burnin, thin, chains, seed, level
        As in :func:`statspai.bayes_regress`.
    continue_from : BayesMethodComparisonResult, optional
        Extend the chains of an earlier fit of the same model without a new
        burn-in.
    verbose : bool, default False
        Print a line when each chain starts and ends.
    keep_burnin : bool, default False
        Keep the burn-in iterations in ``result.burnin_draws``.

    Returns
    -------
    BayesMethodComparisonResult
        ``agreement()`` gives bias and limits of agreement along the scale.

    Notes
    -----
    The errors of a pair are correlated when both methods were applied to the
    same sample or moment. Measurements taken independently of each other
    have ``rho = 0``; the estimate then says so.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> v = np.repeat(rng.normal(50, 8, 40), 4)
    >>> d = pd.DataFrame({"id": np.repeat(np.arange(40), 4)})
    >>> d["old"] = v + rng.normal(0, 4, 160)
    >>> d["new"] = 5 + 0.9 * v + rng.normal(0, 4, 160)
    >>> fit = sp.bayes_method_comparison(d, "old", "new", id="id", draws=1000,
    ...                                  burnin=300, seed=1)
    >>> ols = np.polyfit(d["old"], d["new"], 1)[0]
    >>> bool(ols < 0.8 < fit.params["slope"])
    True

    References
    ----------
    [@carstensen2004comparing]
    """
    check_mcmc_args(draws, burnin, thin, chains)
    if not 0.0 < level < 1.0:
        raise MethodIncompatibility(f"level must be in (0, 1); got {level}.")
    ctl = ChainRun(
        "bayes_method_comparison",
        continue_from=continue_from,
        verbose=verbose,
        keep_burnin=keep_burnin,
    )
    check_columns(
        data, {"reference": reference, "method": method, "id": id}, function=_FN
    )
    if reference == method:
        raise MethodIncompatibility(f"{_FN}: reference and method are one column.")
    work = data[[reference, method, id]].dropna()
    require_finite(work, [reference, method], function=_FN)
    M = work[[reference, method]].to_numpy(dtype=float)
    g, subjects = pd.factorize(work[id])
    n, N = len(subjects), len(M)
    if n < 3:
        raise DataInsufficient(f"{_FN}: {n} subjects.")
    if N < n + 3:
        raise DataInsufficient(
            f"{_FN}: {N} pairs on {n} subjects. Without replicate pairs the "
            "measurement errors cannot be told from the true differences."
        )
    J = np.bincount(g)
    R = M - np.column_stack([np.bincount(g, M[:, j]) / J for j in range(2)])[g]
    within = (R**2).sum(axis=0) / (N - n)
    if np.any(within <= 1e-20 * (M**2).mean(axis=0)):
        raise DataInsufficient(
            f"{_FN}: the replicates of a method do not vary within subjects."
        )
    ab_m = np.broadcast_to(np.asarray(prior_mean, dtype=float), (2,)).copy()
    ab_v = np.broadcast_to(np.asarray(prior_var, dtype=float), (2,)).copy()
    if np.any(~(ab_v > 0)) or not true_prior[1] > 0 or min(variance_prior) <= 0:
        raise MethodIncompatibility(
            f"{_FN}: prior variances and the two numbers of variance_prior must be "
            "positive."
        )
    if sigma_prior is None:
        nu0, S0 = 3.0, 0.02 * np.diag(within)
    else:
        nu0 = float(sigma_prior[0])
        sc = np.asarray(sigma_prior[1], dtype=float)
        S0 = sc * np.eye(2) if sc.ndim == 0 else sc
        if S0.shape != (2, 2) or not nu0 > 1 or np.linalg.eigvalsh(S0)[0] <= 0:
            raise MethodIncompatibility(
                f"{_FN}: sigma_prior must be (df, scale) with df > 1 and scale a "
                "positive number or a positive definite 2 x 2 matrix."
            )
    prior = {
        "ab_mean": ab_m,
        "ab_var": ab_v,
        "mu_mean": float(true_prior[0]),
        "mu_var": float(true_prior[1]),
        "ig": (float(variance_prior[0]), float(variance_prior[1])),
        "nu": nu0,
        "S0": S0,
        "subject": bool(subject_bias),
    }
    pieces, _ = run_sampler(
        ctl,
        _Compare(M, g, prior),
        {"M": M, "g": g, "prior": list(prior.values())},
        draws=draws,
        burnin=burnin,
        thin=thin,
        chains=chains,
        seed=seed,
        default_burnin=2000,
    )
    names = ["intercept", "slope", "mean_true", "sd_true"]
    names += ["sd_subject"] if subject_bias else []
    names += ["sd_reference", "sd_method", "rho"]
    res = assemble(
        BayesMethodComparisonResult,
        ctl,
        pieces,
        names,
        level=level,
        burnin=burnin,
        info={"subjects": n, "pairs": N},
        model="method_comparison",
        formula=f"{method} = intercept + slope * true({reference})",
        n_obs=N,
        sampler="Gibbs",
        acceptance_rate=None,
        prior={
            "intercept, slope": f"N({ab_m.tolist()}, diag {ab_v.tolist()})",
            "mean_true": f"N({true_prior[0]:g}, {true_prior[1]:g})",
            "sd_true^2, sd_subject^2": f"InvGamma({variance_prior[0]:g}, "
            f"{variance_prior[1]:g})",
            "error covariance": f"InvWishart(df {nu0:g}, scale diag "
            f"{np.diag(S0).round(5).tolist()})",
        },
    )
    if not subject_bias:
        res.draws["sd_subject"] = 0.0
    return res  # type: ignore[no-any-return]


__all__ = ["bayes_method_comparison", "BayesMethodComparisonResult"]
