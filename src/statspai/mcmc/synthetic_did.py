"""Bayesian synthetic difference in differences: ``sp.bayes_sdid``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .._input_validation import check_columns, require_finite
from ..exceptions import DataInsufficient, MethodIncompatibility
from ..output._lineage import records_provenance
from ._assemble import assemble
from ._chains import ChainRun
from ._core import check_mcmc_args
from ._gibbs import run_sampler
from ._simplex import SimplexRegression
from .regress import BayesRegressResult

_FN = "sp.bayes_sdid"


@dataclass
class BayesSDIDResult(BayesRegressResult):
    """Posterior of a synthetic difference in differences fitted by
    :func:`bayes_sdid`.

    Everything of :class:`BayesRegressResult`. Parameters: ``att``, the
    average effect on the treated units over the post-treatment periods;
    ``sd_unit`` and ``sd_time``, the residual standard deviations of the two
    weight regressions; ``concentration``, the sum of squared unit weights
    (its inverse is the effective number of controls).

    Attributes
    ----------
    unit_weights, time_weights : pd.DataFrame
        Posterior mean, sd and credible interval of every weight.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> i, t = [v.ravel() for v in np.meshgrid(np.arange(15), np.arange(10))]
    >>> d = pd.DataFrame({"i": i, "t": t, "w": ((i == 0) & (t >= 7)).astype(int)})
    >>> d["y"] = 0.3 * i + 0.1 * t + 2 * d["w"] + rng.normal(0, 0.3, 150)
    >>> fit = sp.bayes_sdid(d, "y", "i", "t", "w", draws=300, burnin=100, seed=1)
    >>> isinstance(fit, sp.BayesSDIDResult)
    True
    >>> round(float(fit.unit_weights["mean"].sum()), 6)
    1.0
    """

    unit_weights: pd.DataFrame = field(default_factory=pd.DataFrame)
    time_weights: pd.DataFrame = field(default_factory=pd.DataFrame)

    _citation_keys = ("arkhangelsky2021synthetic",)

    def prob_effect(self, threshold: float = 0.0) -> float:
        """Posterior probability that the effect exceeds ``threshold``."""
        return float((self.draws["att"] > threshold).mean())


class _SDID:
    """The two weight posteriors and the effect given the weights."""

    def __init__(
        self, pre: np.ndarray, post: np.ndarray, n1: int, zeta2: float, opts: Any
    ) -> None:
        nu, s0, sweeps = opts
        # last row: average of the treated units
        self.pre, self.post, self.n1 = pre, post, n1
        T0 = pre.shape[1]
        co = pre[:-1]
        self.units = SimplexRegression(pre[-1], co.T, zeta2 * T0, nu, s0, sweeps)
        small = (1e-6 * s0) ** 2 * co.shape[0]
        # the mean over the post-treatment periods has its own, smaller noise;
        # s0 only anchors the prior, worth nu observations
        self.times = SimplexRegression(post[:-1], co, small, nu, s0, sweeps)

    def start(self, rng: np.random.Generator, jitter: bool) -> Any:
        return self.units.start(rng, jitter), self.times.start(rng, jitter)

    def step(self, rng: np.random.Generator, st: Any) -> Tuple[Any, float]:
        return (self.units.step(rng, st[0]), self.times.step(rng, st[1])), 1.0

    def row(self, st: Any, rng: np.random.Generator) -> np.ndarray:
        (w, su), (lam, s2) = st
        D = self.post - self.pre @ lam
        h = float(w @ w)
        noise = np.sqrt(s2 * (1.0 / self.n1 + h)) * rng.standard_normal()
        return np.concatenate(
            [[D[-1] - w @ D[:-1] - noise, np.sqrt(su), np.sqrt(s2), h], w, lam]
        )


@records_provenance(_FN, record_defaults=("seed",))
def bayes_sdid(
    data: pd.DataFrame,
    y: str,
    id: str,
    time: str,
    treat: str,
    noise_prior: float = 1.0,
    draws: int = 5000,
    burnin: int = 1000,
    thin: int = 1,
    chains: int = 1,
    seed: Optional[int] = None,
    level: float = 0.95,
    continue_from: Optional[BayesSDIDResult] = None,
    verbose: bool = False,
    keep_burnin: bool = False,
) -> BayesSDIDResult:
    """Bayesian synthetic difference in differences.

    Synthetic difference in differences compares the change of the treated
    units, from a weighted average of the pre-treatment periods to the
    post-treatment mean, with the same change of a weighted average of the
    controls. Here both sets of weights have a posterior distribution, whose
    mode (at any value of the variances) is the estimate of Arkhangelsky et
    al. (2021), and the effect adds the noise of the treated units' own
    outcomes. No placebo or bootstrap replications are needed, so one treated
    unit is enough.

    Parameters
    ----------
    data : DataFrame
        Balanced panel, one row per unit and period.
    y : str
        Outcome.
    id, time : str
        Unit and period.
    treat : str
        Treatment status: 1 for a treated unit from its start of treatment
        on, 0 otherwise. All treated units must start in the same period.
    noise_prior : float
        Both residual variances have an inverse gamma prior worth this many
        observations, centred at the variance of the controls' first
        differences before treatment.
    draws, burnin, thin, chains, seed, level
        As in :func:`statspai.bayes_regress`.
    continue_from : BayesSDIDResult, optional
        Extend the chains of an earlier fit of the same model without a new
        burn-in.
    verbose : bool, default False
        Print a line when each chain starts and ends.
    keep_burnin : bool, default False
        Keep the burn-in iterations in ``result.burnin_draws``.

    Returns
    -------
    BayesSDIDResult

    Notes
    -----
    Two regressions are estimated, each with its own constant and with
    weights that are non-negative and sum to one. Before treatment, the
    treated average on the controls, period by period, gives the unit
    weights ``w``; across controls, the post-treatment mean on the
    pre-treatment outcomes gives the time weights. The prior of ``w`` is
    proportional to ``exp(-zeta^2 T0 |w|^2 / (2 s^2))`` on the simplex, with
    the regularisation ``zeta`` of Arkhangelsky et al. Given the weights, the
    effect is the double difference minus ``N(0, v (1 / N1 + |w|^2))``, with
    ``v`` the residual variance of the second regression: the error of the
    treated average and of the weighted controls, taken as independent across
    units with a common variance. The two regressions are estimated
    separately; the effect does not feed back into the weights.

    Serial correlation enters through ``v``, which is the variance of the
    post-treatment mean given the past and not that of one period. The
    interval describes noise, not a failure of the weights to match: with
    treated units at the edge of the controls, as little as 12 periods before
    treatment and strong factors, 95% intervals covered the truth in 90% of
    simulated panels (85% for the placebo interval of ``sp.sdid``), against
    99% (93%) for treated units in the middle. Treatment
    that starts at different dates is not covered: use
    :func:`statspai.sdid`.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> f = np.cumsum(rng.normal(0, 0.5, 20))
    >>> i, t = [v.ravel() for v in np.meshgrid(np.arange(25), np.arange(20))]
    >>> d = pd.DataFrame({"i": i, "t": t, "w": ((i < 2) & (t >= 15)).astype(int)})
    >>> d["y"] = (1 + i / 25) * f[t] + 3 * d["w"] + rng.normal(0, 0.3, 500)
    >>> fit = sp.bayes_sdid(d, "y", "i", "t", "w", draws=500, burnin=200, seed=1)
    >>> bool(fit.table.loc["att", "lower"] < 3 < fit.table.loc["att", "upper"])
    True

    References
    ----------
    [@arkhangelsky2021synthetic]
    """
    check_mcmc_args(draws, burnin, thin, chains)
    if not 0.0 < level < 1.0:
        raise MethodIncompatibility(f"level must be in (0, 1); got {level}.")
    if not noise_prior > 0:
        raise MethodIncompatibility(
            f"{_FN}: noise_prior must be positive; got {noise_prior}."
        )
    ctl = ChainRun(
        "bayes_sdid",
        continue_from=continue_from,
        verbose=verbose,
        keep_burnin=keep_burnin,
    )
    check_columns(data, {"y": y, "id": id, "time": time, "treat": treat}, function=_FN)
    if data.duplicated([id, time]).any():
        raise MethodIncompatibility(
            f"{_FN}: '{id}' and '{time}' do not identify the rows: "
            f"{int(data.duplicated([id, time]).sum())} are repeated."
        )
    Y = data.pivot(index=id, columns=time, values=y).sort_index(axis=1)
    W = data.pivot(index=id, columns=time, values=treat).sort_index(axis=1)
    holes = int(Y.isna().to_numpy().sum()) + int(
        (W.isna() & Y.notna()).to_numpy().sum()
    )
    if holes:
        raise MethodIncompatibility(
            f"{_FN}: the panel is not balanced: {holes} cells are missing.",
            recovery_hint="Keep the units observed in every period, or fill the "
            "gaps first.",
        )
    require_finite(data, [y], function=_FN)
    D = W.to_numpy(dtype=float)
    if not np.isin(D, (0.0, 1.0)).all():
        raise MethodIncompatibility(f"{_FN}: '{treat}' must be 0 or 1.")
    treated = D.any(axis=1)
    if not treated.any() or treated.all():
        raise DataInsufficient(
            f"{_FN}: {int(treated.sum())} of {len(D)} units are treated; treated "
            "and never-treated units are needed."
        )
    first = D[treated].argmax(axis=1)
    block = first == first[0]
    stays = np.array([D[r, f:].all() for r, f in zip(np.flatnonzero(treated), first)])
    if not block.all() or not stays.all():
        raise MethodIncompatibility(
            f"{_FN}: every treated unit must start in the same period and stay "
            "treated.",
            recovery_hint="sp.sdid(treat=) handles staggered adoption.",
        )
    T0 = int(first[0])
    if T0 < 2 or (~treated).sum() < 2:
        raise DataInsufficient(
            f"{_FN}: {T0} periods before treatment and {int((~treated).sum())} "
            "controls; at least two of each are needed."
        )
    V = Y.to_numpy(dtype=float)
    co, tr = V[~treated], V[treated]
    n1, T1 = len(tr), V.shape[1] - T0
    sigma = float(np.std(np.diff(co[:, :T0], axis=1), ddof=1))
    if not sigma > 1e-10 * float(np.abs(co).max()):
        raise DataInsufficient(
            f"{_FN}: the controls do not vary over the pre-treatment periods."
        )
    zeta2 = float(np.sqrt(n1 * T1)) * sigma**2
    pre = np.vstack([co[:, :T0], tr[:, :T0].mean(axis=0)])
    post = np.append(co[:, T0:].mean(axis=1), tr[:, T0:].mean())
    sampler = _SDID(pre, post, n1, zeta2, (float(noise_prior), sigma, 10))
    pieces, _ = run_sampler(
        ctl,
        sampler,
        {"pre": pre, "post": post, "n1": n1, "zeta2": zeta2, "nu": noise_prior},
        draws=draws,
        burnin=burnin,
        thin=thin,
        chains=chains,
        seed=seed,
        default_burnin=1000,
    )
    controls: List[Any] = list(Y.index[~treated])
    periods: List[Any] = list(Y.columns[:T0])
    head = ["att", "sd_unit", "sd_time", "concentration"]
    names = head + [f"unit[{u}]" for u in controls] + [f"time[{p}]" for p in periods]
    info: Dict[str, Any] = {
        "treated_units": list(Y.index[treated]),
        "treatment_time": Y.columns[T0],
        "controls": len(controls),
        "pre_periods": T0,
        "post_periods": T1,
        "zeta": float(np.sqrt(zeta2)),
    }
    res = assemble(
        BayesSDIDResult,
        ctl,
        pieces,
        names,
        level=level,
        burnin=burnin,
        info=info,
        watch=head,
        model="sdid",
        formula=f"{y} ~ {treat} | {id} + {time}",
        n_obs=int(V.size),
        sampler="Gibbs on the simplex",
        acceptance_rate=None,
        prior={
            "unit weights": f"simplex, exp(-{np.sqrt(zeta2):.4g}^2 T0 |w|^2 / (2 s^2))",
            "time weights": "uniform on the simplex",
            "residual variances": f"InvGamma({noise_prior / 2:g}, "
            f"{noise_prior * sigma**2 / 2:.4g})",
        },
    )
    cols = ["mean", "sd", "lower", "upper"]
    t = res.table[cols]
    k = len(head)
    res.unit_weights = t.iloc[k : k + len(controls)].set_axis(controls)
    res.time_weights = t.iloc[k + len(controls) :].set_axis(periods)
    res.table = res.table.iloc[:k]
    res.params, res.std_errors = res.params.iloc[:k], res.std_errors.iloc[:k]
    return res  # type: ignore[no-any-return]


__all__ = ["bayes_sdid", "BayesSDIDResult"]
