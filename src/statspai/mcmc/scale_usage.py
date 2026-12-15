"""
Rating-scale data with respondents who use the scale differently:
``sp.bayes_scale_usage``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._input_validation import check_columns
from ..exceptions import AssumptionWarning, DataInsufficient, MethodIncompatibility
from ..output._lineage import records_provenance
from ._assemble import assemble
from ._chains import ChainRun
from ._core import check_mcmc_args, normal_prior, spawn_rngs
from ._scale_core import (
    ScalePrior,
    ScaleSampler,
    category_probabilities,
    curvature_range,
    cutpoints,
)
from .mvn_mix import _matrix
from .regress import BayesRegressResult


@dataclass
class BayesScaleUsageResult(BayesRegressResult):
    """Posterior of the scale-usage model.

    ``respondents`` has every respondent's location ``tau`` and spread
    ``sigma`` on the rating scale, ``adjusted`` the latent ratings with
    both taken out, for use in later regressions or clustering.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> tau = rng.normal(0, 1, 100)
    >>> z = 3 + tau[:, None] + rng.normal(size=(100, 4))
    >>> d = pd.DataFrame(np.clip(np.round(z), 1, 5).astype(int),
    ...                  columns=list("abcd"))
    >>> fit = sp.bayes_scale_usage(d, draws=300, burnin=300, seed=1)
    >>> isinstance(fit, sp.BayesScaleUsageResult)
    True
    >>> bool(np.corrcoef(fit.respondents["tau"], tau)[0, 1] > 0.8)
    True
    """

    respondents: Any = field(default=None, repr=False)
    adjusted: Any = field(default=None, repr=False)
    _scale: Any = field(default=None, repr=False)

    def _design(self, data: Optional[pd.DataFrame]) -> np.ndarray:
        raise MethodIncompatibility(
            "sp.bayes_scale_usage: the model has no regressors to predict from.",
            recovery_hint="Use .respondents, .adjusted or .rating_shares().",
        )

    def cut_points(self) -> pd.DataFrame:
        """Posterior mean and interval of the cut points between the
        ratings."""
        k = self._scale["k"]
        e = self.draws["e"].to_numpy() if "e" in self.draws else np.zeros(1)
        cuts = np.array([cutpoints(k, v)[1:-1] for v in e])  # type: ignore[index]
        lo = 0.5 * (1.0 - self.level)
        return pd.DataFrame(
            {
                "mean": cuts.mean(axis=0),
                "lower": np.quantile(cuts, lo, axis=0),
                "upper": np.quantile(cuts, 1.0 - lo, axis=0),
            },
            index=pd.Index([f"{d}|{d + 1}" for d in range(1, k)], name="cut"),
        )

    def rating_shares(self, max_draws: int = 500) -> pd.DataFrame:
        """Share of every rating per item: observed, predicted for a
        respondent from the population, and predicted for one who uses the
        scale in the average way (``tau = 0``, mean ``ln sigma``)."""
        st = self._scale
        rng = np.random.default_rng(0)
        take = np.linspace(0, len(self.draws) - 1, min(max_draws, len(self.draws)))
        rows = self.draws.iloc[take.astype(int)]
        items, k = st["items"], st["k"]
        mu = rows[[f"mean({c})" for c in items]].to_numpy()
        sd = np.sqrt(rows[[f"var({c})" for c in items]].to_numpy())
        l11, l12, l22 = (
            rows[c].to_numpy()
            for c in ("var(tau)", "cov(tau,ln_sigma)", "var(ln_sigma)")
        )
        e = rows["e"].to_numpy() if "e" in rows else np.zeros(len(rows))
        every = np.zeros((len(items), k))
        average = np.zeros((len(items), k))
        for s in range(len(rows)):
            cut = cutpoints(k, e[s])
            assert cut is not None
            u = rng.standard_normal((200, 2))
            ls = l22[s] + np.sqrt(l22[s]) * u[:, 0]
            t = l12[s] / np.sqrt(l22[s]) * u[:, 0]
            t = t + np.sqrt(max(l11[s] - l12[s] ** 2 / l22[s], 0.0)) * u[:, 1]
            m = mu[s] + t[:, None]
            every += category_probabilities(cut, m, sd[s] * np.exp(ls)[:, None]).mean(
                axis=0
            )
            average += category_probabilities(cut, mu[s], sd[s] * np.exp(l22[s]))
        x = st["x"]
        seen = np.array(
            [[(x[:, j] == d + 1).mean() for d in range(k)] for j in range(len(items))]
        )
        index = pd.MultiIndex.from_product(
            [items, range(1, k + 1)], names=["item", "rating"]
        )
        return pd.DataFrame(
            {
                "observed": seen.ravel(),
                "predicted": every.ravel() / len(rows),
                "average_use": average.ravel() / len(rows),
            },
            index=index,
        )


@records_provenance("sp.bayes_scale_usage", record_defaults=("seed",))
def bayes_scale_usage(
    data: pd.DataFrame,
    items: Optional[Sequence[str]] = None,
    k: Optional[int] = None,
    prior_mean: Any = None,
    prior_var: Any = 100.0,
    sigma_prior: Optional[Tuple[float, Any]] = None,
    usage_prior: Optional[Tuple[float, Any]] = None,
    curvature: float = 0.1,
    draws: int = 5000,
    burnin: int = 2000,
    thin: int = 1,
    chains: int = 1,
    seed: Optional[int] = None,
    level: float = 0.95,
    continue_from: Any = None,
    verbose: bool = False,
    keep_burnin: bool = False,
) -> BayesScaleUsageResult:
    """Multivariate ratings with scale-usage heterogeneity.

    On a 1 to ``k`` scale some respondents use only the top, others only
    the middle. That alone correlates all items. Here the latent ratings
    are ``y_i = mu + tau_i + sigma_i z_i`` with ``z_i ~ N(0, Sigma)``: the
    respondent's location ``tau_i`` and spread ``sigma_i`` are separated
    from the items' means and covariance. R ``bayesm::rscaleUsage``
    (Rossi, Allenby and McCulloch 2005, case study 3).

    Parameters
    ----------
    data : DataFrame
        One row per respondent, one column per question, whole ratings
        1, ..., ``k``.
    items : list of str, optional
        The questions; every numeric column by default. All must be on the
        same scale. Rows with a missing rating are dropped with a warning.
    k : int, optional
        Number of scale points; the largest rating in the data by default.
    prior_mean, prior_var
        Normal prior of the item means; default mean ``k / 2`` and
        variance 100.
    sigma_prior : (df, scale), optional
        ``Sigma ~ IW(df, scale)``; default ``(p + 3, (p + 3) I)``.
    usage_prior : (df, scale), optional
        ``Lambda ~ IW(df, scale)`` for the covariance of
        ``(tau_i, ln sigma_i)``; default ``(20, 17 diag(4, 0.5))``, the
        informative prior of ``bayesm``: the spread of ``sigma_i`` is hard
        to learn from a few questions.
    curvature : float, default 0.1
        ``e`` in the cut points ``c_d = a + b d + e d^2`` is uniform on
        ``(-curvature, curvature)``, where needed shortened to keep the
        cut points increasing; ``a`` and ``b`` hold their mean and
        variance at those of ``d + 0.5``. 0 fixes equally spaced cut
        points. With three scale points ``e`` is zero.
    draws, burnin, thin, chains, seed, level
        As in :func:`statspai.bayes_regress`. The proposals adapt during
        the burn-in.
    continue_from : BayesScaleUsageResult, optional
        Extend the chains of an earlier fit of the same data and prior;
        equal, draw for draw, to one longer run.
    verbose : bool, default False
        Print a line when each chain starts and ends.
    keep_burnin : bool, default False
        Keep the burn-in iterations in ``result.burnin_draws``.

    Returns
    -------
    BayesScaleUsageResult
        Parameters ``mean(<item>)``, ``var(<item>)``, ``corr(<a>,<b>)``
        (of the items with scale usage taken out), ``var(tau)``,
        ``cov(tau,ln_sigma)``, ``var(ln_sigma)`` and ``e``. Tables
        ``respondents`` and ``adjusted``; methods ``cut_points()`` and
        ``rating_shares()``.

    Notes
    -----
    ``(tau_i, ln sigma_i)`` has mean ``(0, var(ln_sigma))``, the
    convention of ``bayesm``, which sets the mode of ``sigma_i`` to one.
    ``tau_i`` and ``sigma_i`` are learned from a respondent's own answers,
    so the model needs a good number of questions each.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> tau, sig = rng.normal(0, 1, 150), np.exp(rng.normal(0, 0.3, 150))
    >>> z = 4 + tau[:, None] + sig[:, None] * rng.normal(size=(150, 5))
    >>> d = pd.DataFrame(np.clip(np.round(z), 1, 7).astype(int),
    ...                  columns=list("abcde"))
    >>> fit = sp.bayes_scale_usage(d, k=7, draws=400, burnin=400, seed=1)
    >>> bool(d.corr().loc["a", "b"] > 0.3 > abs(fit.params["corr(a,b)"]))
    True

    References
    ----------
    [@rossi2001overcoming], [@rossi2005bayesian]
    """
    check_mcmc_args(draws, burnin, thin, chains)
    who = "bayes_scale_usage"
    ctl = ChainRun(
        who, continue_from=continue_from, verbose=verbose, keep_burnin=keep_burnin
    )
    if not 0.0 < level < 1.0:
        raise MethodIncompatibility(f"level must be in (0, 1); got {level}.")
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            f"sp.{who}: data must be a pandas DataFrame; got {type(data).__name__}."
        )
    if items is None:
        cols = [str(c) for c in data.select_dtypes("number").columns]
    else:
        cols = [items] if isinstance(items, str) else [str(c) for c in items]
    if len(cols) < 2 or len(set(cols)) < len(cols):
        raise MethodIncompatibility(
            f"sp.{who}: items= must name at least two columns, each once."
        )
    check_columns(data, {"items": cols}, function=f"sp.{who}")
    frame = data[cols].dropna()
    if len(frame) < len(data):
        warnings.warn(
            f"sp.{who}: {len(data) - len(frame)} of {len(data)} respondents with "
            "a missing rating were dropped.",
            AssumptionWarning,
            stacklevel=2,
        )
    raw = frame.to_numpy(dtype=float)
    n, p = raw.shape
    if n < p + 2:
        raise DataInsufficient(f"sp.{who}: {n} respondents for {p} items.")
    k = int(raw.max()) if k is None else int(k)
    if k < 3 or not np.all(raw == np.round(raw)) or raw.min() < 1 or raw.max() > k:
        raise MethodIncompatibility(
            f"sp.{who}: ratings must be whole numbers from 1 to k, with k at "
            f"least 3; found values from {raw.min():g} to {raw.max():g} with k={k}.",
            recovery_hint="Recode the scale to 1, ..., k and pass k=.",
        )
    if not 0.0 <= curvature <= 1.0:
        raise MethodIncompatibility(f"sp.{who}: curvature must be in [0, 1].")
    x = raw.astype(int)
    m0, _, A = normal_prior(
        p, k / 2.0 if prior_mean is None else prior_mean, prior_var, cols
    )
    nu0, V0 = (p + 3.0, (p + 3.0) * np.eye(p))
    if sigma_prior is not None:
        nu0 = float(sigma_prior[0])
        V0 = _matrix(sigma_prior[1], p, "the scale of sigma_prior")
    l_nu, l_V = 20.0, 17.0 * np.diag([4.0, 0.5])
    if usage_prior is not None:
        l_nu = float(usage_prior[0])
        l_V = _matrix(usage_prior[1], 2, "the scale of usage_prior")
    if nu0 <= p - 1 or l_nu <= 1:
        raise MethodIncompatibility(
            f"sp.{who}: the df of sigma_prior must exceed {p - 1} and that of "
            "usage_prior 1."
        )
    prior = ScalePrior(m0, A, nu0, V0, l_nu, l_V, curvature_range(k, curvature))
    moves = prior.e_range[1] > prior.e_range[0]
    pairs = [(a, b) for a in range(p) for b in range(a + 1, p)]
    names: List[str] = [f"mean({c})" for c in cols] + [f"var({c})" for c in cols]
    names += [f"corr({cols[a]},{cols[b]})" for a, b in pairs]
    names += ["var(tau)", "cov(tau,ln_sigma)", "var(ln_sigma)"]
    names += ["e"] if moves else []
    ia, ib = [a for a, _ in pairs], [b for _, b in pairs]

    ctl.setup(
        {
            "x": x,
            "k": k,
            "items": cols,
            "m0": m0,
            "A": A,
            "nu0": nu0,
            "V0": V0,
            "l_nu": l_nu,
            "l_V": l_V,
            "e_range": np.array(prior.e_range),
        },
        chains=chains,
        thin=thin,
        burnin=burnin,
        draws=draws,
        seed=seed,
        default_burnin=2000,
        make_rngs=lambda m: spawn_rngs(seed, m),
        exact=True,
    )
    pieces = []
    sums = {key: np.zeros(n) for key in ("tau", "tau2", "sigma", "sigma2")}
    adj = np.zeros((n, p))
    for ch in range(ctl.chains):
        ctl.begin(ch)
        rng = ctl.rngs[ch]
        smp = ScaleSampler(x, k, prior)
        if ctl.continuing:
            smp.set_state(ctl.prev_state(ch))
        else:
            smp.start()
            if ctl.chains > 1:
                smp.mu = smp.mu + 0.3 * rng.standard_normal(p)
        out = np.empty((draws, len(names)))
        burn = np.empty((ctl.burnin if ctl.keep_burnin else 0, len(names)))
        kept = 0
        for it in range(ctl.n_iter):
            smp.sweep(rng, it if it < ctl.burnin else None)
            take = it >= ctl.burnin and (it - ctl.burnin) % ctl.thin == 0
            if not (take or it < len(burn)):
                continue
            sd = np.sqrt(np.diag(smp.Sigma))
            row = np.concatenate(
                [
                    smp.mu,
                    sd**2,
                    (smp.Sigma / np.outer(sd, sd))[ia, ib],
                    [smp.Lam[0, 0], smp.Lam[0, 1], smp.Lam[1, 1]],
                    [smp.e] if moves else [],
                ]
            )
            if take:
                out[kept] = row
                kept += 1
                sig = np.exp(smp.ls)
                for key, val in (
                    ("tau", smp.tau),
                    ("tau2", smp.tau**2),
                    ("sigma", sig),
                    ("sigma2", sig**2),
                ):
                    sums[key] += val
                adj += (smp.y - smp.tau[:, None] - smp.mu) / sig[:, None] + smp.mu
            else:
                burn[it] = row
        pieces.append(out)
        ctl.end(ch, smp.get_state(), burn=burn)
    if ctl.prev is not None:
        for key, val in ctl.prev._scale["sums"].items():
            sums[key] += val
        adj += ctl.prev._scale["adjusted_sum"]
    total = ctl.draws_per_chain * ctl.chains
    tau, sigma = sums["tau"] / total, sums["sigma"] / total

    def sd_of(second: str, mean: np.ndarray) -> np.ndarray:
        return np.asarray(np.sqrt(np.maximum(sums[second] / total - mean**2, 0.0)))

    info: Dict[str, Any] = {"items": cols, "scale_points": k}
    res: BayesScaleUsageResult = assemble(
        BayesScaleUsageResult,
        ctl,
        pieces,
        names,
        level=level,
        burnin=burnin,
        info=info,
        stacklevel=4,
        model="scale_usage",
        formula=" + ".join(cols),
        n_obs=n,
        sampler="Gibbs with data augmentation and Metropolis steps",
        acceptance_rate=None,
        prior={
            "prior_mean": m0,
            "prior_var": prior_var,
            "Sigma": f"InvWishart({nu0:g}, scale)",
            "sigma_scale": V0,
            "Lambda": f"InvWishart({l_nu:g}, scale)",
            "usage_scale": l_V,
            "e": f"uniform on ({prior.e_range[0]:.4g}, {prior.e_range[1]:.4g})",
        },
        _model=None,
        respondents=pd.DataFrame(
            {
                "tau": tau,
                "tau_sd": sd_of("tau2", tau),
                "sigma": sigma,
                "sigma_sd": sd_of("sigma2", sigma),
            },
            index=frame.index,
        ),
        adjusted=pd.DataFrame(adj / total, index=frame.index, columns=cols),
        _scale={"x": x, "k": k, "items": cols, "sums": sums, "adjusted_sum": adj},
    )
    # share of the inverse-Wishart scale in each variance's posterior scale
    mean = res.draws.mean()
    share = {f"var({c})": V0[j, j] / (nu0 + n - p - 1) for j, c in enumerate(cols)}
    share["var(tau)"] = l_V[0, 0] / (l_nu + n - 3.0)
    share["var(ln_sigma)"] = l_V[1, 1] / (l_nu + n - 3.0)
    share = {name: float(v / mean[name]) for name, v in share.items()}
    info["prior_share"] = share
    heavy = {name: v for name, v in share.items() if v > 0.25}
    if heavy:
        notes = res.diagnostics_info["warnings"]
        notes.append(
            f"sp.{who}: the prior supplies "
            + ", ".join(f"{100 * v:.0f}% of {name}" for name, v in heavy.items())
            + ". With few respondents the spread of scale usage follows "
            "usage_prior= (and the items' variances sigma_prior=); report how the "
            "results move with it."
        )
        warnings.warn(notes[-1], AssumptionWarning, stacklevel=2)
    object.__setattr__(
        res, "_citation_keys", ("rossi2001overcoming", "rossi2005bayesian")
    )
    return res


__all__ = ["BayesScaleUsageResult", "bayes_scale_usage"]
