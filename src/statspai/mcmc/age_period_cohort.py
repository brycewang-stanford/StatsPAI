"""Bayesian age-period-cohort model of rates: ``sp.bayes_apc``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import sparse

from .._input_validation import check_columns, require_finite
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import DataInsufficient, MethodIncompatibility
from ..output._lineage import records_provenance
from ._assemble import assemble
from ._chains import ChainRun
from ._core import check_mcmc_args, refuse_idle
from ._lgm import Effect, Hyper, LatentGaussian
from ._lgm_effects import build_effect
from ._lgm_fit import run_field
from .nested_laplace import make_likelihood
from .regress import BayesRegressResult


@dataclass
class BayesAPCResult(BayesRegressResult):
    """Posterior of an age-period-cohort model fitted by :func:`bayes_apc`.

    Everything of :class:`BayesRegressResult`; every age, period and cohort
    effect is a parameter (``age[3]``), on the log scale.

    Attributes
    ----------
    effects : pd.DataFrame
        One row per level: ``effect``, ``level``, the posterior of the log
        effect and, in ``ratio``, ``ratio_lower`` and ``ratio_upper``, its
        exponential: a rate per unit of exposure for age, a rate ratio for
        period and cohort.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> a, p = [v.ravel() for v in np.meshgrid(np.arange(6), np.arange(5))]
    >>> d = pd.DataFrame({"a": a, "p": p, "n": 1000.0})
    >>> d["y"] = rng.poisson(d["n"] * np.exp(-4 + 0.3 * a - 0.05 * (p - a)))
    >>> fit = sp.bayes_apc(d, "y", "a", "p", exposure="n", draws=300,
    ...                    burnin=200, seed=1)
    >>> isinstance(fit, sp.BayesAPCResult)
    True
    >>> fit.effects.groupby("effect").size().to_dict()
    {'age': 6, 'cohort': 10, 'period': 5}
    """

    effects: pd.DataFrame = field(default_factory=pd.DataFrame)
    _rates: Any = field(default=None, repr=False)

    _citation_keys = ("berzuini1994bayesian", "knorrheld2001projections")

    def posterior_epred(
        self, data: Optional[pd.DataFrame] = None, index: Optional[Any] = None
    ) -> np.ndarray:
        """Draws of the rate per unit of exposure of every cell used."""
        if data is not None:
            raise MethodIncompatibility(
                "posterior_epred: the rates are available for the cells of the "
                "fit; a new period or cohort has no effect to use."
            )
        x, A, off, _, _ = self._rates
        x = x if index is None else x[np.asarray(index)]
        return np.asarray(np.exp(x @ A.T + off))

    def log_lik(
        self, data: Optional[pd.DataFrame] = None, index: Optional[Any] = None
    ) -> np.ndarray:
        """Log probability of every cell's count under every draw."""
        if data is not None:
            raise MethodIncompatibility("log_lik is kept for the fitted cells only.")
        x, A, off, lik, th = self._rates
        if index is not None:
            x, th = x[np.asarray(index)], th[np.asarray(index)]
        return np.vstack([lik.logp(e, t) for e, t in zip(x @ A.T + off, th)])

    def predict(
        self,
        data: Optional[pd.DataFrame] = None,
        what: str = "mean",
        level: Optional[float] = None,
    ) -> Union[np.ndarray, pd.DataFrame]:
        """Fitted rates: posterior means, or ``what='interval'``."""
        mu = self.posterior_epred(data)
        if what == "mean":
            return np.asarray(mu.mean(axis=0))
        if what != "interval":
            raise MethodIncompatibility(
                f"what must be 'mean' or 'interval'; got {what!r}."
            )
        lo = (1.0 - (self.level if level is None else float(level))) / 2.0
        return pd.DataFrame(
            {
                "mean": mu.mean(axis=0),
                "lower": np.quantile(mu, lo, axis=0),
                "upper": np.quantile(mu, 1.0 - lo, axis=0),
            }
        )

    def plot(self, ax: Any = None, **kwargs: Any) -> Any:  # type: ignore[override]
        """Three panels: age rates, period and cohort rate ratios, with
        credible bands. ``kind=`` passes to the trace plots of
        :class:`BayesRegressResult`."""
        if kwargs:
            return super().plot(**kwargs)
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(11, 3.4)) if ax is None else (None, ax)
        for a, name in zip(axes, ("age", "period", "cohort")):
            t = self.effects[self.effects["effect"] == name]
            pos = np.arange(len(t))
            a.fill_between(pos, t["ratio_lower"], t["ratio_upper"], alpha=0.25)
            a.plot(pos, t["ratio"])
            a.set_xticks(pos[:: max(len(t) // 6, 1)])
            a.set_xticklabels([str(v) for v in t["level"]][:: max(len(t) // 6, 1)])
            a.set_xlabel(name)
            a.set_ylabel("rate" if name == "age" else "rate ratio")
        return fig, axes


def _as_sd(eff: Effect, name: str) -> None:
    h = eff.hypers[0]
    eff.hypers[0] = Hyper(
        name,
        h.log_prior,
        lambda t: np.exp(-0.5 * np.asarray(t, dtype=float)),
        3.0,
        h.prior_text,
    )


@records_provenance("sp.bayes_apc", record_defaults=("seed",))
def bayes_apc(
    data: pd.DataFrame,
    y: str,
    age: str,
    period: str,
    cohort: Optional[str] = None,
    exposure: Optional[str] = None,
    covariates: Optional[Sequence[str]] = None,
    order: int = 2,
    drift: Literal["cohort", "period"] = "cohort",
    overdispersion: bool = False,
    trials: Optional[str] = None,
    smooth_prior: Any = ("pc", 1.0, 0.01),
    prior_var: float = 1000.0,
    draws: int = 4000,
    burnin: int = 1000,
    thin: int = 1,
    chains: int = 1,
    seed: Optional[int] = None,
    level: float = 0.95,
    continue_from: Optional[BayesAPCResult] = None,
    verbose: bool = False,
    keep_burnin: bool = False,
) -> BayesAPCResult:
    """Bayesian age-period-cohort model with random-walk priors.

    The count in a cell is Poisson with mean
    ``exposure * exp(age_a + period_p + cohort_c)``, and each set of effects
    has a random-walk prior that shrinks neighbouring levels toward a smooth
    curve. The model of Berzuini and Clayton (1994) and of R ``BAMP``.

    Parameters
    ----------
    data : DataFrame
        One row per cell. Cells may be missing from the table. With
        ``covariates`` there may be several rows per cell.
    y : str
        Number of cases.
    age, period : str
        Age group and period: equally spaced numbers, or ordered
        categoricals.
    cohort : str, optional
        Cohort index. By default ``period - age``, which is right when age
        and period are in the same unit (years and years, or codes of groups
        of equal width).
    exposure : str, optional
        Person-time. Rates are per unit of it.
    covariates : list of str, optional
        Numeric columns with a log-linear effect.
    order : {2, 1}
        Order of the random walks. The second order penalises changes of
        slope and leaves a straight line free; the first order penalises
        changes of level.
    drift : {'cohort', 'period'}
        Age, period and cohort are linearly dependent, so one linear trend
        cannot be told apart from the others. With ``order=2`` the named
        effect carries it and the other one is constrained to have no linear
        trend. Fitted rates and the curvature of every effect do not depend
        on this choice; the slopes do. With ``order=1`` only the zero-sum
        constraints are imposed and the prior settles the trend.
    overdispersion : bool
        Add an independent normal effect per row.
    trials : str, optional
        Population at risk: the counts are then binomial with a logit link
        instead of Poisson.
    smooth_prior : tuple or dict
        Prior of the standard deviation of the random-walk increments:
        ``("pc", u, a)`` for ``P(sd > u) = a``, ``("half_cauchy", scale)``,
        ``("half_normal", scale)``, ``("exponential", rate)`` or
        ``("gamma", shape, rate)`` on the precision (WinBUGS ``dgamma``). A
        dict sets it by ``"age"``, ``"period"``, ``"cohort"`` and
        ``"overdispersion"``.
    prior_var : float
        Prior variance of the covariate coefficients (mean zero).
    draws, burnin, thin, chains, seed, level
        As in :func:`statspai.bayes_regress`.
    continue_from : BayesAPCResult, optional
        Extend the chains of an earlier fit of the same model without a new
        burn-in.
    verbose : bool, default False
        Print a line when each chain starts and ends.
    keep_burnin : bool, default False
        Keep the burn-in iterations in ``result.burnin_draws``.

    Returns
    -------
    BayesAPCResult
        Period and cohort effects sum to zero, so the age effects are log
        rates at an average period and cohort.

    Notes
    -----
    Sampled in one block, as in :func:`statspai.bayes_gam`: the
    one-at-a-time updates of WinBUGS mix very slowly on this model. The same
    model can be fitted without simulation by :func:`statspai.inla`, with
    three ``"rw2"`` effects and ``constraint="trend"`` on one of them.

    A prior that starts each walk with two nearly flat normals whose
    precision is a fraction of the random walk's, common in WinBUGS code, is
    the same model with slightly different shape parameters: every
    unpenalised level adds one half to the shape of the gamma prior of that
    precision.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> a, p = [v.ravel() for v in np.meshgrid(np.arange(7), np.arange(6))]
    >>> d = pd.DataFrame({"a": a, "p": p, "n": 5000.0})
    >>> d["y"] = rng.poisson(d["n"] * np.exp(-5 + 0.4 * a + 0.1 * (p - a)))
    >>> fit = sp.bayes_apc(d, "y", "a", "p", exposure="n", draws=500,
    ...                    burnin=300, seed=1)
    >>> t = fit.effects.set_index(["effect", "level"])["mean"]
    >>> bool(t["cohort", 5] > t["cohort", -6])
    True

    References
    ----------
    [@berzuini1994bayesian; @knorrheld2001projections; @knorrheld2002block]
    """
    check_mcmc_args(draws, burnin, thin, chains)
    if order not in (1, 2):
        raise MethodIncompatibility(f"sp.bayes_apc: order must be 1 or 2; got {order}.")
    if drift not in ("cohort", "period"):
        raise MethodIncompatibility(
            f"sp.bayes_apc: drift must be 'cohort' or 'period'; got {drift!r}."
        )
    if not 0.0 < level < 1.0:
        raise MethodIncompatibility(f"level must be in (0, 1); got {level}.")
    if not prior_var > 0:
        raise MethodIncompatibility("sp.bayes_apc: prior_var must be positive.")
    refuse_idle(
        "bayes_apc",
        {
            "drift": (drift != "cohort" and order == 1, "order=2"),
            "prior_var": (prior_var != 1000.0 and not covariates, "covariates="),
        },
    )
    if exposure and trials:
        raise MethodIncompatibility(
            "sp.bayes_apc: exposure= is for Poisson counts and trials= for "
            "binomial counts; give one of them."
        )
    ctl = ChainRun(
        "bayes_apc",
        continue_from=continue_from,
        verbose=verbose,
        keep_burnin=keep_burnin,
    )
    covs = [covariates] if isinstance(covariates, str) else list(covariates or [])
    roles: Dict[str, Any] = {"y": y, "age": age, "period": period}
    for nm, v in (("cohort", cohort), ("exposure", exposure), ("trials", trials)):
        if v:
            roles[nm] = v
    if covs:
        roles["covariates"] = covs
    check_columns(data, roles, function="sp.bayes_apc")
    cols = list(dict.fromkeys([v for v in roles.values() if isinstance(v, str)] + covs))
    work = data.loc[data[cols].notna().all(axis=1)].reset_index(drop=True)
    numeric = [v for v in (y, exposure, trials) if v] + covs
    require_finite(work, numeric, function="sp.bayes_apc")
    n = len(work)
    frame = pd.DataFrame({"age": work[age], "period": work[period]})
    if cohort is None:
        parts = []
        for nm in ("period", "age"):
            v = frame[nm]
            if isinstance(v.dtype, pd.CategoricalDtype):
                v = v.cat.codes
            if not pd.api.types.is_numeric_dtype(v):
                raise MethodIncompatibility(
                    f"sp.bayes_apc: {nm} must be numeric or an ordered "
                    "categorical to derive the cohort.",
                    recovery_hint="Pass cohort=.",
                )
            parts.append(v.to_numpy(dtype=float))
        frame["cohort"] = parts[0] - parts[1]
    else:
        frame["cohort"] = work[cohort]
    spec_prior = (
        dict(smooth_prior)
        if isinstance(smooth_prior, dict)
        else {k: smooth_prior for k in ("age", "period", "cohort", "overdispersion")}
    )
    unknown = sorted(set(spec_prior) - {"age", "period", "cohort", "overdispersion"})
    if unknown:
        raise MethodIncompatibility(
            f"sp.bayes_apc: smooth_prior has unknown entries {unknown}."
        )
    blocks: List[Tuple[Effect, Any]] = []
    for nm in ("age", "period", "cohort"):
        con: Optional[str] = "sum"
        if nm == "age":
            con = None
        elif order == 2 and nm != drift:
            con = "trend"
        eff, Z = build_effect(
            nm,
            {
                "model": f"rw{order}",
                "prior": spec_prior.get(nm, ("pc", 1.0, 0.01)),
                "constraint": con,
            },
            frame,
        )
        _as_sd(eff, f"sd:{nm}")
        blocks.append((eff, Z))
    if overdispersion:
        frame["overdispersion"] = np.arange(n)
        eff, Z = build_effect(
            "overdispersion",
            {"prior": spec_prior.get("overdispersion", ("pc", 1.0, 0.01))},
            frame,
        )
        _as_sd(eff, "sd:overdispersion")
        blocks.append((eff, Z))
    counts = work[y].to_numpy(dtype=float)
    if n < 4 or counts.sum() == 0:
        raise DataInsufficient(
            f"sp.bayes_apc: {n} cells with {counts.sum():g} cases in total."
        )
    lik = make_likelihood(
        "binomial" if trials else "poisson",
        counts,
        np.ones(n),
        work[trials].to_numpy(dtype=float) if trials else None,
        work[exposure].to_numpy(dtype=float) if exposure else None,
        None,
        None,
        "bayes_apc",
        y,
    )
    X = work[covs].to_numpy(dtype=float).reshape(n, len(covs))
    if covs and _matrix_rank(np.column_stack([np.ones(n), X])) <= len(covs):
        raise MethodIncompatibility(
            "sp.bayes_apc: the covariates are collinear or constant."
        )
    model = LatentGaussian(
        lik, X, covs, blocks, prior_mean=0.0, prior_prec=1.0 / prior_var
    )
    shown = blocks[:3]
    names = (
        list(covs)
        + [f"{e.label}[{lv}]" for e, _ in shown for lv in e.levels]
        + [h.name for h in model.hypers]
    )
    cut = shown[-1][0].cols.stop
    thetas, fields, rate = run_field(
        ctl,
        model,
        {
            "y": counts,
            "X": X,
            "codes": [np.asarray(Z.argmax(axis=1)).ravel() for _, Z in blocks],
            "exposure": work[exposure].to_numpy(dtype=float) if exposure else None,
            "trials": work[trials].to_numpy(dtype=float) if trials else None,
            "prior": [h.prior_text for h in model.hypers] + [prior_var, order, drift],
        },
        draws=draws,
        burnin=burnin,
        thin=thin,
        chains=chains,
        seed=seed,
        default_burnin=1000,
    )

    def report(t: np.ndarray, x: np.ndarray) -> np.ndarray:
        return np.column_stack([x[:, :cut], model.natural(t)])

    ctl.map_rows(lambda b: report(b[:, : model.d], b[:, model.d :]))
    prev = ctl.prev
    lab = None if prev is None else prev.chain
    res = assemble(
        BayesAPCResult,
        ctl,
        [report(t, x) for t, x in zip(thetas, fields)],
        names,
        level=level,
        burnin=burnin,
        info={
            "order": order,
            "drift": drift if order == 2 else None,
            "constraints": "period and cohort effects sum to zero"
            + (
                f"; no linear trend in {'period' if drift == 'cohort' else 'cohort'}"
                if order == 2
                else ""
            ),
            "levels": {e.label: len(e.levels) for e, _ in shown},
        },
        model="apc",
        formula=f"{y} ~ age + period + cohort" + "".join(f" + {c}" for c in covs),
        n_obs=n,
        sampler="one-block Metropolis-Hastings with elliptical slice moves",
        acceptance_rate=ctl.rate(rate, None if prev is None else prev.acceptance_rate),
        prior={
            **{h.name: h.prior_text for h in model.hypers},
            "effects": f"random walks of order {order}",
            **({"covariates": f"N(0, {prior_var:g})"} if covs else {}),
        },
    )
    A = model.A.toarray() if sparse.issparse(model.A) else model.A
    res._rates = (
        ctl.stack(fields, None if prev is None else prev._rates[0], lab),
        A,
        model.offset,
        lik,
        ctl.stack(thetas, None if prev is None else prev._rates[4], lab),
    )
    rows = []
    for e, _ in shown:
        for lv in e.levels:
            t = res.table.loc[f"{e.label}[{lv}]"]
            rows.append(
                {
                    "effect": e.label,
                    "level": lv,
                    **{
                        c: float(t[c])
                        for c in ("mean", "sd", "lower", "median", "upper")
                    },
                    "ratio": float(np.exp(t["median"])),
                    "ratio_lower": float(np.exp(t["lower"])),
                    "ratio_upper": float(np.exp(t["upper"])),
                }
            )
    res.effects = pd.DataFrame(rows)
    return res  # type: ignore[no-any-return]


__all__ = ["bayes_apc", "BayesAPCResult"]
