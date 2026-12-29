"""Bayesian recurrent-event model with shared frailty: ``sp.bayes_recurrent``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse, special

from .._input_validation import check_columns, require_finite
from ..core._linalg import matrix_rank as _matrix_rank
from ..core.utils import create_design_matrices, refuse_no_intercept
from ..exceptions import DataInsufficient, MethodIncompatibility
from ..output._lineage import records_provenance
from ._assemble import assemble
from ._chains import ChainRun
from ._core import check_mcmc_args, is_default, note_default_prior, refuse_idle
from ._lgm import Effect, Hyper, LatentGaussian, Likelihood, PoissonLik, WeibullLik
from ._lgm_effects import build_effect
from ._lgm_fit import run_field
from .regress import BayesRegressResult

_FN = "sp.bayes_recurrent"


@dataclass
class BayesRecurrentResult(BayesRegressResult):
    """Posterior of a recurrent-event model fitted by :func:`bayes_recurrent`.

    Everything of :class:`BayesRegressResult`; the coefficients are log
    hazard ratios given the frailty.

    Attributes
    ----------
    frailties : pd.DataFrame
        One row per subject: number of events, time at risk and the posterior
        of the log frailty. Empty without frailty.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame({"id": np.repeat(np.arange(30), 3)})
    >>> d["x"] = np.repeat(rng.integers(0, 2, 30), 3)
    >>> d["gap"] = rng.exponential(np.exp(-0.7 * d["x"]))
    >>> d["stop"] = d.groupby("id")["gap"].cumsum()
    >>> d["event"] = 1
    >>> fit = sp.bayes_recurrent("stop + event ~ x", d, id="id", draws=300,
    ...                          burnin=200, seed=1)
    >>> isinstance(fit, sp.BayesRecurrentResult)
    True
    >>> fit.hazard_ratios().index.tolist()
    ['x']
    """

    frailties: pd.DataFrame = field(default_factory=pd.DataFrame)
    _parts: Any = field(default=None, repr=False)

    _citation_keys = ("duchateau2003evolution", "knorrheld2002block")

    def hazard_ratios(self, level: Optional[float] = None) -> pd.DataFrame:
        """Posterior median and credible interval of the hazard ratios."""
        lo = (1.0 - (self.level if level is None else float(level))) / 2.0
        b = np.exp(self.draws[self._parts["slopes"]])
        return pd.DataFrame(
            {
                "hazard_ratio": b.median(),
                "lower": b.quantile(lo),
                "upper": b.quantile(1.0 - lo),
            }
        )

    def log_lik(
        self, data: Optional[pd.DataFrame] = None, index: Optional[Any] = None
    ) -> np.ndarray:
        """Log likelihood contribution of every row of the estimation sample
        (one at-risk interval) given the frailties, under every draw."""
        if data is not None:
            raise MethodIncompatibility(
                "BayesRecurrentResult.log_lik is kept for the fitted rows only."
            )
        p = self._parts
        x, th = p["field"], p["theta"]
        if index is not None:
            x, th = x[np.asarray(index)], th[np.asarray(index)]
        eta = np.asarray(x @ p["A"].T)
        out = np.vstack([p["lik"].logp(e, t) for e, t in zip(eta, th)])
        if p["row"] is None:
            return out
        n = self.n_obs
        agg = np.zeros((len(out), n))
        np.add.at(agg.T, p["row"], (out + p["const"]).T)
        return agg

    def survival(
        self,
        data: pd.DataFrame,
        times: Sequence[float],
        frailty: Literal["typical", "new"] = "new",
        level: Optional[float] = None,
        seed: Optional[int] = 0,
    ) -> pd.DataFrame:
        """Posterior of the probability of no event by each time.

        The clock starts at zero: the time since the last event with
        ``timescale='gap'`` and the time since entry otherwise.

        Parameters
        ----------
        data : DataFrame
            Covariate rows.
        times : sequence of float
            Positive times.
        frailty : {'new', 'typical'}
            Average over the frailty of a new subject, or a subject whose log
            frailty is zero.
        level : float, optional
            Mass of the credible interval.
        seed : int, optional
            Seed of the frailty draws.
        """
        p = self._parts
        tt = np.atleast_1d(np.asarray(times, dtype=float))
        if np.any(~(tt > 0)):
            raise MethodIncompatibility(f"{_FN}: times must be positive.")
        if frailty not in ("new", "typical"):
            raise MethodIncompatibility(
                f"frailty must be 'new' or 'typical'; got {frailty!r}."
            )
        X = p["design"](data)
        b = self.draws[p["slopes"]].to_numpy()
        eta = b @ X.T  # draws by rows
        if frailty == "new" and "sd:frailty" in self.draws:
            rng = np.random.default_rng(seed)
            eta = eta + (
                self.draws["sd:frailty"].to_numpy()[:, None]
                * rng.standard_normal((len(b), 1))
            )
        H = p["cumhaz"](self.draws, tt)  # draws by times
        lo = (1.0 - (self.level if level is None else float(level))) / 2.0
        rows = []
        for i in range(X.shape[0]):
            S = np.exp(-H * np.exp(eta[:, [i]]))
            q = np.quantile(S, [lo, 1.0 - lo], axis=0)
            for j, t in enumerate(tt):
                rows.append((data.index[i], t, S[:, j].mean(), q[0, j], q[1, j]))
        return pd.DataFrame(rows, columns=["row", "time", "survival", "lower", "upper"])


def _shape_hyper(prior: Any) -> Hyper:
    try:
        a, b = (float(v) for v in prior)
    except (TypeError, ValueError):
        a = b = -1.0
    if not (a > 0 and b > 0):
        raise MethodIncompatibility(
            f"{_FN}: shape_prior must be the (shape, rate) of a gamma prior; "
            f"got {prior!r}."
        )
    c = a * np.log(b) - special.gammaln(a)
    return Hyper(
        "shape",
        lambda t: float(c + a * t - b * np.exp(min(t, 700.0))),
        lambda t: np.exp(np.asarray(t, dtype=float)),
        0.0,
        f"Gamma(shape {a:g}, rate {b:g})",
    )


def _intervals(
    work: pd.DataFrame, id: str, time: str, entry: Optional[str]
) -> Tuple[np.ndarray, np.ndarray]:
    """Start and stop of every row; the start is the subject's previous stop
    when no entry column is given."""
    stop = work[time].to_numpy(dtype=float)
    if entry is None:
        # in the order of the data: sorting by time would hide gap times
        # passed by mistake
        prev = work.groupby(id, observed=True, sort=False)[time].shift()
        start = prev.fillna(0.0).to_numpy(dtype=float)
        if np.any(stop <= start):
            raise MethodIncompatibility(
                f"{_FN}: {int(np.sum(stop <= start))} rows do not end after the "
                f"subject's previous row. '{time}' must be the calendar time of "
                "the end of each interval, not its length, and the rows of a "
                "subject must be in time order.",
                recovery_hint="Sort the data, pass entry= with the start of each "
                "interval, or cumulate the gap times within subject first.",
            )
        return start, stop
    start = work[entry].to_numpy(dtype=float)
    if np.any(start < 0) or np.any(stop <= start):
        raise MethodIncompatibility(
            f"{_FN}: every row needs 0 <= entry < time; "
            f"{int(np.sum((start < 0) | (stop <= start)))} rows do not."
        )
    return start, stop


def _split(
    a: np.ndarray, b: np.ndarray, d: np.ndarray, cuts: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rows of the Poisson form of a piecewise constant hazard: the original
    row, the piece, the exposure and the event in it."""
    edges = np.concatenate([[0.0], cuts, [np.inf]])
    expo = np.clip(
        np.minimum(b[:, None], edges[1:]) - np.maximum(a[:, None], edges[:-1]), 0, None
    )
    row, piece = np.nonzero(expo > 0)
    last = np.searchsorted(edges, b, side="left") - 1
    return row, piece, expo[row, piece], d[row] * (piece == last[row])


@records_provenance(_FN, record_defaults=("seed",))
def bayes_recurrent(
    formula: str,
    data: pd.DataFrame,
    id: str,
    entry: Optional[str] = None,
    timescale: Literal["gap", "calendar"] = "gap",
    baseline: Literal["weibull", "exponential", "piecewise"] = "weibull",
    cuts: Any = 5,
    frailty: bool = True,
    frailty_prior: Sequence[Any] = ("half_normal", 1.0),
    shape_prior: Sequence[float] = (1.0, 1.0),
    prior_mean: Any = 0.0,
    prior_var: Any = 100.0,
    draws: int = 4000,
    burnin: int = 1000,
    thin: int = 1,
    chains: int = 1,
    seed: Optional[int] = None,
    level: float = 0.95,
    continue_from: Optional[BayesRecurrentResult] = None,
    verbose: bool = False,
    keep_burnin: bool = False,
) -> BayesRecurrentResult:
    """Bayesian proportional hazards model for repeated events per subject.

    Each subject contributes one row per interval at risk: one for every
    event and a last censored one. A normal random effect on the log hazard,
    the frailty, makes the events of one subject dependent. Baseline hazards
    are Weibull, exponential or piecewise constant.

    Parameters
    ----------
    formula : str
        ``"time + event ~ x + z"``: ``time`` is the calendar time at which
        the interval ends and ``event`` is 1 when it ends with an event.
    data : DataFrame
        One row per interval at risk. Rows with a missing value are dropped.
    id : str
        Subject identifier.
    entry : str, optional
        Start of each interval. By default the end of the subject's previous
        row (the rows must be in time order), and zero for the first.
    timescale : {'gap', 'calendar'}
        Clock of the baseline hazard: the time since the previous event (the
        clock restarts) or the time since the origin (it goes on, with
        delayed entry at the start of each interval).
    baseline : {'weibull', 'exponential', 'piecewise'}
        With ``'weibull'`` the hazard is ``v t^(v-1) exp(xb + u)``;
        ``'piecewise'`` is constant between the cut points.
    cuts : int or sequence of float
        Piecewise baseline only: the cut points, or the number of pieces,
        with about the same number of events in each.
    frailty : bool
        ``False`` for independent intervals.
    frailty_prior : tuple
        Prior of the standard deviation of the log frailty:
        ``("half_normal", scale)``, ``("half_cauchy", scale)``,
        ``("exponential", rate)``, ``("pc", u, a)`` for ``P(sd > u) = a`` or
        ``("gamma", shape, rate)`` on the precision.
    shape_prior : (float, float)
        Shape and rate of the gamma prior of the Weibull shape.
    prior_mean, prior_var : float or sequence
        Independent normal prior of the coefficients, in the order of the
        table (the constant first; with a piecewise baseline one log hazard
        per piece first).
    draws, burnin, thin, chains, seed, level
        As in :func:`statspai.bayes_regress`.
    continue_from : BayesRecurrentResult, optional
        Extend the chains of an earlier fit of the same model without a new
        burn-in.
    verbose : bool, default False
        Print a line when each chain starts and ends.
    keep_burnin : bool, default False
        Keep the burn-in iterations in ``result.burnin_draws``.

    Returns
    -------
    BayesRecurrentResult

    Notes
    -----
    Stata fits the same model by maximum likelihood with ``mestreg ||id:,
    distribution(weibull) nohr``, after ``stset`` in gap or calendar time. A
    frailty compares subjects at risk at the same time: effects of
    covariates are conditional on it, and larger than the ratio of marginal
    hazards.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame({"id": np.repeat(np.arange(40), 4)})
    >>> d["x"] = np.repeat(rng.integers(0, 2, 40), 4)
    >>> u = np.repeat(rng.normal(0, 0.5, 40), 4)
    >>> d["gap"] = rng.weibull(1.5, 160) * np.exp(-(0.8 * d["x"] + u) / 1.5)
    >>> d["stop"], d["event"] = d.groupby("id")["gap"].cumsum(), 1
    >>> fit = sp.bayes_recurrent("stop + event ~ x", d, id="id", draws=500,
    ...                          burnin=200, seed=1)
    >>> list(fit.params.index)
    ['Intercept', 'x', 'shape', 'sd:frailty']
    >>> bool(1.2 < fit.params["shape"] < 1.8)
    True

    References
    ----------
    [@duchateau2003evolution; @knorrheld2002block]
    """
    check_mcmc_args(draws, burnin, thin, chains)
    for nm, v, ok in (
        ("timescale", timescale, ("gap", "calendar")),
        ("baseline", baseline, ("weibull", "exponential", "piecewise")),
    ):
        if v not in ok:
            raise MethodIncompatibility(f"{_FN}: {nm} must be one of {ok}; got {v!r}.")
    if not 0.0 < level < 1.0:
        raise MethodIncompatibility(f"level must be in (0, 1); got {level}.")
    ctl = ChainRun(
        "bayes_recurrent",
        continue_from=continue_from,
        verbose=verbose,
        keep_burnin=keep_burnin,
    )
    lhs, _, rhs = formula.partition("~")
    names_l = [v.strip() for v in lhs.split("+")]
    if len(names_l) != 2 or not rhs.strip():
        raise MethodIncompatibility(
            f"{_FN}: write the formula as 'time + event ~ x'; got {formula!r}."
        )
    refuse_no_intercept(formula, _FN)
    time, event = names_l
    roles = {"time": time, "event": event, "id": id}
    if entry:
        roles["entry"] = entry
    check_columns(data, roles, function=_FN)
    work = data.reset_index(drop=True)
    work = work[work[list(roles.values())].notna().all(axis=1)]
    require_finite(work, [v for k, v in roles.items() if k != "id"], function=_FN)
    _, X_df = create_design_matrices(f"{time} ~ {rhs}", work)
    # rows of the previous intervals define the starts, so they are found
    # before rows with a missing covariate leave
    start, stop = _intervals(work, id, time, entry)
    keep = work.index.isin(X_df.index)
    start, stop, work = start[keep], stop[keep], work.loc[X_df.index]
    d = work[event].to_numpy(dtype=float)
    n = len(work)
    if not np.isin(d, (0.0, 1.0)).all():
        raise MethodIncompatibility(f"{_FN}: '{event}' must be 0 or 1.")
    if d.sum() < 2:
        raise DataInsufficient(f"{_FN}: {int(d.sum())} events in {n} rows.")
    a, b = (np.zeros(n), stop - start) if timescale == "gap" else (start, stop)

    idle_cuts = baseline != "piecewise" and not (np.ndim(cuts) == 0 and cuts == 5)
    refuse_idle(
        "bayes_recurrent",
        {
            "cuts": (idle_cuts, "baseline='piecewise'"),
            "frailty_prior": (
                not frailty and tuple(frailty_prior) != ("half_normal", 1.0),
                "frailty=True",
            ),
        },
    )
    slopes = [c for c in X_df.columns if c not in ("Intercept", "const")]
    X = X_df[slopes].to_numpy(dtype=float)
    info_d = getattr(X_df, "design_info", None)
    lik: Likelihood
    row: Optional[np.ndarray] = None
    const = 0.0
    edges: np.ndarray = np.empty(0)
    if baseline == "piecewise":
        if np.ndim(cuts) == 0:
            k = int(cuts)
            if k < 1:
                raise MethodIncompatibility(f"{_FN}: cuts must be at least 1; got {k}.")
            q = np.unique(np.quantile(b[d > 0], np.arange(1, k) / k)) if k > 1 else []
            edges = np.asarray(q, dtype=float)
            edges = edges[edges < b[d > 0].max()]
        else:
            edges = np.asarray(cuts, dtype=float)
            if np.any(~(edges > 0)) or np.any(np.diff(edges) <= 0):
                raise MethodIncompatibility(
                    f"{_FN}: cuts must be positive and increasing; got {cuts!r}."
                )
        row, piece, expo, ev = _split(a, b, d, edges)
        J = edges.size + 1
        seen = np.bincount(piece, weights=ev, minlength=J)
        if np.any(np.bincount(piece, minlength=J) == 0):
            raise MethodIncompatibility(
                f"{_FN}: nobody is at risk in pieces "
                f"{np.flatnonzero(np.bincount(piece, minlength=J) == 0).tolist()}."
            )
        D = (piece[:, None] == np.arange(J)).astype(float)
        XX = np.column_stack([D, X[row]])
        front = [f"log_hazard[{j + 1}]" for j in range(J)]
        lik = PoissonLik(ev, expo, np.ones(len(ev)))
        const = -(ev * np.log(expo))  # the Poisson density counts d log(exposure)
        pieces_info: Any = {"cuts": edges.tolist(), "events": seen.tolist()}
    else:
        XX = np.column_stack([np.ones(n), X])
        front = ["Intercept"]
        shape = _shape_hyper(shape_prior) if baseline == "weibull" else None
        lik = WeibullLik(d, a, b, shape)
        pieces_info = None
    names = front + slopes
    if _matrix_rank(XX) < XX.shape[1]:
        raise MethodIncompatibility(
            f"{_FN}: the covariates are collinear (with the baseline).",
            recovery_hint="Drop a redundant column.",
        )
    K = len(names)
    m0 = np.broadcast_to(np.asarray(prior_mean, dtype=float), (K,)).copy()
    v0 = np.broadcast_to(np.asarray(prior_var, dtype=float), (K,)).copy()
    if np.any(~(v0 > 0)):
        raise MethodIncompatibility(f"{_FN}: prior_var must be positive.")

    blocks: List[Tuple[Effect, Any]] = []
    ids = work[id].reset_index(drop=True)
    if frailty:
        if ids.nunique() < 2:
            raise DataInsufficient(f"{_FN}: a frailty needs at least two subjects.")
        eff, Z = build_effect(
            "frailty", {"prior": tuple(frailty_prior)}, pd.DataFrame({"frailty": ids})
        )
        h = eff.hypers[0]
        eff.hypers[0] = Hyper(
            "sd:frailty",
            h.log_prior,
            lambda t: np.exp(-0.5 * np.asarray(t, dtype=float)),
            2.0,
            h.prior_text,
        )
        blocks.append((eff, Z if row is None else sparse.csr_matrix(Z)[row]))
    model = LatentGaussian(lik, XX, names, blocks, prior_mean=m0, prior_prec=1.0 / v0)
    thetas, fields, rate = run_field(
        ctl,
        model,
        {
            "X": XX,
            "d": d,
            "a": a,
            "b": b,
            "id": pd.factorize(ids)[0],
            "prior": [h.prior_text for h in model.hypers],
            "normal": [m0, v0],
            "baseline": baseline,
        },
        draws=draws,
        burnin=burnin,
        thin=thin,
        chains=chains,
        seed=seed,
        default_burnin=1000,
    )

    def report(t: np.ndarray, x: np.ndarray) -> np.ndarray:
        return np.column_stack([x[:, :K], model.natural(t)]) if model.d else x[:, :K]

    ctl.map_rows(lambda r: report(r[:, : model.d], r[:, model.d :]))
    res = assemble(
        BayesRecurrentResult,
        ctl,
        [report(t, x) for t, x in zip(thetas, fields)],
        names + [h.name for h in model.hypers],
        level=level,
        burnin=burnin,
        info={
            "timescale": timescale,
            "baseline": baseline,
            "pieces": pieces_info,
            "subjects": int(ids.nunique()),
            "events": int(d.sum()),
            "time_at_risk": float((b - a).sum()),
        },
        model="recurrent",
        formula=formula,
        n_obs=n,
        sampler="one-block Metropolis-Hastings with elliptical slice moves",
        acceptance_rate=ctl.rate(
            rate, None if ctl.prev is None else ctl.prev.acceptance_rate
        ),
        prior={
            "coefficients": "independent normal, mean "
            f"{np.unique(m0).tolist()}, variance {np.unique(v0).tolist()}",
            **{h.name: h.prior_text for h in model.hypers},
        },
    )
    if is_default(prior_var, 100.0):
        t = res.table.loc[names]
        note_default_prior(
            res.diagnostics_info["warnings"],
            names,
            t["mean"].to_numpy(),
            t["sd"].to_numpy(),
            m0,
            np.sqrt(v0),
        )
    prev = ctl.prev
    lab = None if prev is None else prev.chain
    field_all = ctl.stack(fields, None if prev is None else prev._parts["field"], lab)
    theta_all = ctl.stack(thetas, None if prev is None else prev._parts["theta"], lab)

    def design(new: pd.DataFrame) -> np.ndarray:
        if not slopes:
            return np.zeros((len(new), 0))
        if info_d is not None:
            from ._core import design_for

            return np.asarray(design_for(info_d, names=slopes, data=new))
        return np.asarray(new[slopes].to_numpy(dtype=float))

    def cumhaz(dr: pd.DataFrame, t: np.ndarray) -> np.ndarray:
        if baseline == "piecewise":
            e = np.concatenate([[0.0], edges, [np.inf]])
            w = np.clip(np.minimum(t[:, None], e[1:]) - e[:-1], 0, None)
            return np.asarray(np.exp(dr[front].to_numpy()) @ w.T)
        v = dr["shape"].to_numpy()[:, None] if baseline == "weibull" else 1.0
        return np.asarray(np.exp(dr["Intercept"].to_numpy()[:, None]) * t**v)

    res._parts = {
        "slopes": slopes,
        "field": field_all,
        "theta": theta_all,
        "A": model.A,
        "lik": lik,
        "row": row,
        "const": const,
        "design": design,
        "cumhaz": cumhaz,
    }
    if frailty:
        eff = blocks[0][0]
        u = field_all[:, eff.cols]
        lo = (1.0 - level) / 2.0
        g = pd.DataFrame({"id": ids, "events": d, "at_risk": b - a})
        tot = g.groupby("id", observed=True)[["events", "at_risk"]].sum()
        res.frailties = pd.DataFrame(
            {
                "id": eff.levels,
                "events": tot["events"].reindex(eff.levels).to_numpy(),
                "time_at_risk": tot["at_risk"].reindex(eff.levels).to_numpy(),
                "mean": u.mean(axis=0),
                "sd": u.std(axis=0, ddof=1),
                "lower": np.quantile(u, lo, axis=0),
                "upper": np.quantile(u, 1.0 - lo, axis=0),
            }
        )
    return res  # type: ignore[no-any-return]


__all__ = ["bayes_recurrent", "BayesRecurrentResult"]
