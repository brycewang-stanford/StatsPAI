"""
Bayesian proportional hazards: ``sp.bayes_cox``.

Two treatments of the baseline hazard:

* ``baseline='partial'`` uses Cox's partial likelihood as the likelihood of
  the coefficients. It is the limit of the marginal likelihood under a gamma
  process prior on the cumulative baseline hazard that carries no information
  (Kalbfleisch 1978).
* ``baseline='piecewise'`` is a full model: a hazard that is constant on
  intervals with independent gamma priors on the levels. The levels integrate
  out, so the sampler works on the coefficients alone, and they are then drawn
  exactly given the coefficients.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import special

from .._frame_input import accepts_frames
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import DataInsufficient, MethodIncompatibility
from ..output._lineage import records_provenance
from . import _models as M
from ._chains import ChainRun
from ._coef_prior import CoefPrior
from ._core import check_mcmc_args, note_default_prior, prediction_design, refuse_idle
from ._models_ext import _VectorPrior
from ._run_model import run_model
from .custom import _warn_mixing
from .regress import BayesRegressResult

__all__ = ["bayes_cox", "BayesCoxResult"]


class _Partial:
    """Log partial likelihood with delayed entry, strata and ties."""

    def __init__(
        self,
        t: np.ndarray,
        d: np.ndarray,
        entry: Optional[np.ndarray],
        strata: np.ndarray,
        ties: str,
    ) -> None:
        self.parts: List[Dict[str, np.ndarray]] = []
        self.labels: List[Any] = []
        for s in np.unique(strata):
            idx = np.flatnonzero(strata == s)
            order = idx[np.argsort(-t[idx], kind="stable")]
            times = np.unique(t[idx][d[idx] > 0])
            if times.size == 0:
                continue
            desc = -t[order]
            # number of subjects with exit time >= each event time
            upto = np.searchsorted(desc, -times, side="right")
            ev = order[d[order] > 0]
            which = np.searchsorted(times, t[ev])
            count = np.bincount(which, minlength=times.size)
            part = {"order": order, "upto": upto, "ev": ev, "which": which}
            part["times"], part["count"] = times, count.astype(float)
            part["row"] = np.repeat(np.arange(times.size), count)
            frac = np.concatenate([np.arange(c) / c for c in count])
            part["frac"] = frac if ties == "efron" else np.zeros(frac.size)
            if entry is not None:
                eo = idx[np.argsort(-entry[idx], kind="stable")]
                part["entry_order"] = eo
                # not yet at risk: entry >= the event time
                part["late"] = np.searchsorted(-entry[eo], -times, side="right")
            self.parts.append(part)

    def risk(self, part: Dict[str, np.ndarray], w: np.ndarray) -> np.ndarray:
        cum = np.cumsum(w[part["order"]])
        out = cum[part["upto"] - 1]
        if "late" in part:
            late = np.append(0.0, np.cumsum(w[part["entry_order"]]))
            out = out - late[part["late"]]
        return np.asarray(out)

    def __call__(self, eta: np.ndarray) -> float:
        val = 0.0
        for part in self.parts:
            top = float(eta[part["order"]].max())
            w = np.exp(eta - top)
            risk = self.risk(part, w)[part["row"]]
            tied = np.bincount(part["which"], w[part["ev"]], part["times"].size)
            den = risk - part["frac"] * tied[part["row"]]
            if not np.all(den > 0):
                return float("-inf")
            val += float((eta[part["ev"]] - top).sum() - np.log(den).sum())
        return val


class _PiecewiseBaseline:
    """Interval exposures and event counts, one set of levels per stratum."""

    def __init__(
        self,
        t: np.ndarray,
        d: np.ndarray,
        entry: Optional[np.ndarray],
        strata: np.ndarray,
        cuts: np.ndarray,
        prior: Tuple[float, float],
    ) -> None:
        self.cuts = cuts
        self.a, self.b = prior
        self.labels = list(np.unique(strata))
        edges = np.concatenate([[0.0], cuts, [np.inf]])
        j = edges.size - 1
        start = np.zeros_like(t) if entry is None else entry
        self.exposure = np.clip(
            np.minimum(t[:, None], edges[1:]) - np.maximum(start[:, None], edges[:-1]),
            0.0,
            None,
        )
        # an event at a cutpoint belongs to the interval that ends there
        self.where = np.searchsorted(cuts, t, side="left")
        self.code = np.searchsorted(self.labels, strata)
        self.j, self.d = j, d
        s = len(self.labels)
        self.events = np.zeros((s, j))
        np.add.at(self.events, (self.code[d > 0], self.where[d > 0]), 1.0)
        self.const = float(
            s * j * (self.a * np.log(self.b) - special.gammaln(self.a))
            + special.gammaln(self.a + self.events).sum()
        )

    def totals(self, eta: np.ndarray) -> np.ndarray:
        """``sum_i exp(eta_i) * exposure`` by stratum and interval."""
        part = np.exp(eta)[:, None] * self.exposure
        out = np.zeros_like(self.events)
        np.add.at(out, self.code, part)
        return out

    def __call__(self, eta: np.ndarray) -> float:
        tot = self.totals(eta)
        return float(
            self.const
            + eta[self.d > 0].sum()
            - ((self.a + self.events) * np.log(self.b + tot)).sum()
        )

    def rvs(self, rng: np.random.Generator, eta: np.ndarray) -> np.ndarray:
        return np.asarray(rng.gamma(self.a + self.events) / (self.b + self.totals(eta)))


class _CoxModel(_VectorPrior, M._RWModel):
    name = "cox"
    #: no outcome on the scale of a regression: the predictive methods of
    #: the regression result do not apply
    no_design = True

    def __init__(
        self,
        y: np.ndarray,
        X: np.ndarray,
        names: Sequence[str],
        prior: CoefPrior,
        tune: Optional[float],
        likelihood: Any,
    ) -> None:
        super().__init__(y, X, names, prior.b0, prior.B0, tune)
        self.coef_prior = prior
        self.likelihood = likelihood
        #: means taken off the regressors
        self.x_mean = np.zeros(self.k)

    def log_lik(self, theta: np.ndarray) -> float:
        with np.errstate(over="ignore", invalid="ignore"):
            return float(self.likelihood(self.X @ theta[: self.k]))


class BayesCoxResult(BayesRegressResult):
    """Posterior of a proportional hazards model (:func:`bayes_cox`).

    A :class:`BayesRegressResult` (``table``, ``draws``, ``summary()``,
    ``diagnostics()``, ``log_marginal_likelihood()``) with the survival
    quantities. Coefficients are log hazard ratios.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"x": rng.normal(size=120)})
    >>> t = rng.exponential(np.exp(-0.8 * df["x"]))
    >>> df["time"], df["died"] = np.minimum(t, 2.0), (t < 2.0).astype(int)
    >>> fit = sp.bayes_cox("time + died ~ x", df, draws=1000, burnin=200, seed=1)
    >>> isinstance(fit, sp.BayesCoxResult)
    True
    >>> bool(fit.hazard_ratios().loc["x", "lower"] > 1)
    True
    """

    _citation_keys = ("kalbfleisch1978nonparametric", "cox1972regression")

    def hazard_ratios(self) -> pd.DataFrame:
        """Posterior of ``exp(beta)``: mean, median and credible interval."""
        hr = np.exp(self.draws)
        a = 0.5 * (1.0 - self.level)
        return pd.DataFrame(
            {
                "mean": hr.mean(),
                "median": hr.median(),
                "lower": hr.quantile(a),
                "upper": hr.quantile(1.0 - a),
                "prob_above_1": (hr > 1).mean(),
            }
        )

    def baseline_hazard(
        self, draws: int = 1000, seed: Optional[int] = None
    ) -> pd.DataFrame:
        """Posterior of the baseline hazard (at ``x = 0``).

        Piecewise model: the level of every interval. Partial likelihood:
        the cumulative baseline hazard at the event times, drawn from its
        conditional posterior under the gamma process prior whose limit the
        partial likelihood is (independent gamma increments centred at the
        Breslow estimate).
        """
        kind = self.model_info["baseline"]
        beta = self._thinned(draws)
        rng = np.random.default_rng(seed)
        lik = self._model.likelihood
        frames = []
        a = 0.5 * (1.0 - self.level)
        for s, (grid, vals) in self._baseline_draws(beta, rng).items():
            q = np.quantile(vals, [a, 0.5, 1.0 - a], axis=0)
            out = pd.DataFrame(
                {
                    "mean": vals.mean(axis=0),
                    "lower": q[0],
                    "median": q[1],
                    "upper": q[2],
                }
            )
            if kind == "piecewise":
                out.insert(0, "from", np.append(0.0, lik.cuts))
                out.insert(1, "to", np.append(lik.cuts, np.inf))
            else:
                out.insert(0, "time", grid)
            if self.model_info["strata"] is not None:
                out.insert(0, "stratum", s)
            frames.append(out)
        return pd.concat(frames, ignore_index=True)

    def _thinned(self, draws: int) -> np.ndarray:
        arr = self.draws.to_numpy()
        take = np.linspace(0, len(arr) - 1, min(int(draws), len(arr))).astype(int)
        return np.asarray(arr[take])

    def _baseline_draws(
        self, beta: np.ndarray, rng: np.random.Generator
    ) -> Dict[Any, Tuple[np.ndarray, np.ndarray]]:
        """By stratum: interval levels, or cumulative hazards at the event
        times, one row per draw of the coefficients."""
        mdl, lik = self._model, self._model.likelihood
        shift = beta @ mdl.x_mean
        out: Dict[Any, Tuple[np.ndarray, np.ndarray]] = {}
        if isinstance(lik, _PiecewiseBaseline):
            lev = np.stack([lik.rvs(rng, mdl.X @ b) for b in beta])
            lev *= np.exp(-shift)[:, None, None]
            return {s: (lik.cuts, lev[:, i]) for i, s in enumerate(lik.labels)}
        for s, part in zip(lik.labels, lik.parts):
            inc = np.stack(
                [
                    rng.gamma(part["count"]) / lik.risk(part, np.exp(mdl.X @ b))
                    for b in beta
                ]
            )
            cum = np.cumsum(inc, axis=1) * np.exp(-shift)[:, None]
            out[s] = (part["times"], cum)
        return out

    def survival(
        self,
        data: pd.DataFrame,
        times: Sequence[float],
        *,
        draws: int = 1000,
        seed: Optional[int] = None,
    ) -> pd.DataFrame:
        """Posterior survival probabilities of new subjects.

        Parameters
        ----------
        data : pd.DataFrame
            One row per subject, with the regressors (and the stratum).
        times : sequence of float
        draws : int, default 1000
            Posterior draws used, spread over the chain.
        seed : int, optional

        Returns
        -------
        pd.DataFrame
            ``row`` (index of ``data``), ``time``, ``mean``, ``lower``,
            ``median``, ``upper``.
        """
        t = np.atleast_1d(np.asarray(times, dtype=float))
        if t.ndim != 1 or np.any(~np.isfinite(t)) or np.any(t < 0):
            raise MethodIncompatibility(
                "survival: times must be finite and not negative."
            )
        X = self._regressors(data)
        beta = self._thinned(draws)
        by = self._baseline_draws(beta, np.random.default_rng(seed))
        sname = self.model_info["strata"]
        label = data[sname].to_numpy() if sname else np.array(list(by) * len(data))
        unknown = set(pd.unique(label)) - set(by)
        if unknown:
            raise MethodIncompatibility(
                f"survival: strata {sorted(map(str, unknown))} have no events in the "
                "estimation sample."
            )
        rows = []
        a = 0.5 * (1.0 - self.level)
        for i in range(len(data)):
            grid, vals = by[label[i]]
            if self.model_info["baseline"] == "piecewise":
                edge = np.append(0.0, grid)
                part = np.clip(t[:, None] - edge, 0.0, np.append(np.diff(edge), np.inf))
                cum = vals @ part.T
            else:
                padded = np.column_stack([np.zeros(len(vals)), vals])
                cum = padded[:, np.searchsorted(grid, t, side="right")]
            surv = np.exp(-cum * np.exp(beta @ X[i])[:, None])
            q = np.quantile(surv, [a, 0.5, 1.0 - a], axis=0)
            rows.append(
                pd.DataFrame(
                    {
                        "row": data.index[i],
                        "time": t,
                        "mean": surv.mean(axis=0),
                        "lower": q[0],
                        "median": q[1],
                        "upper": q[2],
                    }
                )
            )
        return pd.concat(rows, ignore_index=True)

    def _regressors(self, data: pd.DataFrame) -> np.ndarray:
        names = ["Intercept"] + list(self.draws.columns)
        X = prediction_design(self._design_info, names, data)
        return np.asarray(X[:, 1:])

    def log_lik(
        self, data: Optional[pd.DataFrame] = None, index: Optional[Any] = None
    ) -> np.ndarray:
        """Pointwise log-likelihood of the piecewise model, with the baseline
        levels drawn given each draw of the coefficients (for
        :func:`statspai.loo` and :func:`statspai.waic`).

        The partial likelihood has no term per subject and is refused.
        """
        lik = self._model.likelihood
        if not isinstance(lik, _PiecewiseBaseline):
            raise MethodIncompatibility(
                "log_lik: the partial likelihood is not a product over subjects.",
                recovery_hint="Fit baseline='piecewise' for sp.loo and sp.waic.",
            )
        if data is not None:
            raise MethodIncompatibility(
                "log_lik: only the estimation sample is available for a Cox model.",
                recovery_hint="Call log_lik() without data.",
            )
        beta = self.draws.to_numpy() if index is None else self.draws.to_numpy()[index]
        rng = np.random.default_rng(0)
        out = np.empty((len(beta), self._model.n))
        for i, b in enumerate(beta):
            eta = self._model.X @ b
            lev = lik.rvs(rng, eta)[lik.code]
            out[i] = -np.exp(eta) * (lik.exposure * lev).sum(axis=1)
            out[i] += np.where(
                lik.d > 0, eta + np.log(lev[np.arange(len(eta)), lik.where]), 0.0
            )
        return out


def _fail(text: str, hint: str = "") -> MethodIncompatibility:
    hint = hint or "sp.describe_function('bayes_cox') lists the accepted values."
    return MethodIncompatibility(f"sp.bayes_cox: {text}", recovery_hint=hint)


def _default_cuts(t: np.ndarray, d: np.ndarray, pieces: int) -> np.ndarray:
    """Interior cutpoints with about the same number of events in each piece."""
    ev = t[d > 0]
    q = np.quantile(ev, np.arange(1, pieces) / pieces)
    q = np.unique(q)
    return np.asarray(q[q < ev.max()])


@accepts_frames
@records_provenance("sp.bayes_cox", record_defaults=("seed",))
def bayes_cox(
    formula: str,
    data: pd.DataFrame,
    *,
    event: Optional[str] = None,
    entry: Optional[str] = None,
    strata: Optional[str] = None,
    baseline: str = "partial",
    ties: str = "efron",
    cuts: Union[int, Sequence[float], None] = None,
    baseline_prior: Optional[Tuple[float, float]] = None,
    prior_mean: Any = 0.0,
    prior_var: Any = None,
    coef_prior: Any = None,
    constraints: Any = None,
    draws: int = 10000,
    burnin: int = 2000,
    thin: int = 1,
    chains: int = 1,
    seed: Optional[int] = None,
    level: float = 0.95,
    tune: Optional[float] = None,
    inits: Any = None,
    continue_from: Optional[BayesCoxResult] = None,
    verbose: bool = False,
    keep_burnin: bool = False,
) -> BayesCoxResult:
    """Bayesian Cox proportional hazards regression.

    Parameters
    ----------
    formula : str
        ``"time + event ~ x1 + x2"``, ``"Surv(time, event) ~ x1 + x2"`` or
        ``"Surv(entry, time, event) ~ x1 + x2"``, as in :func:`statspai.cox`.
    data : pd.DataFrame
        Rows with a missing value are dropped.
    event : str, optional
        Event indicator (1 = event, 0 = censored) when the formula does not
        name it.
    entry : str, optional
        Time at which the subject came under observation.
    strata : str, optional
        Separate baseline hazards by the values of this column.
    baseline : {'partial', 'piecewise'}, default 'partial'
        ``'partial'``: the partial likelihood, the limit of a gamma process
        prior on the baseline that carries no information. ``'piecewise'``:
        a hazard constant between cutpoints, a full likelihood that allows
        :func:`statspai.loo` and Bayes factors (Stata ``bayes: streg,
        distribution(exponential)`` on data split at the cutpoints).
    ties : {'efron', 'breslow'}, default 'efron'
        Tied event times in the partial likelihood.
    cuts : int or sequence of float, optional
        Piecewise: the number of intervals, or the interior cutpoints.
        Default one interval per ten events, at most ten, placed at
        quantiles of the event times.
    baseline_prior : (shape, rate), optional
        Piecewise: gamma prior of every level at the mean of the
        regressors. Default shape 0.01 with the rate that centres it at the
        overall event rate.
    prior_mean, prior_var
        Normal prior of the log hazard ratios, as in
        :func:`statspai.bayes_regress`; mean 0 and variance 100 by default.
    coef_prior : dict or str, optional
        Other priors by coefficient: ``{"x": "cauchy(0, 2.5)"}``; normal,
        Student-t, Cauchy, Laplace or flat.
    constraints : str, list or dict, optional
        Linear inequalities such as ``"x > 0"``.
    draws, burnin, thin, chains, seed, level, tune, inits, continue_from, \
verbose, keep_burnin
        As in :func:`statspai.bayes_regress`.

    Returns
    -------
    BayesCoxResult

    Notes
    -----
    The marginal likelihood of a partial-likelihood fit compares models for
    the same subjects and event times only.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"x": rng.normal(size=150), "z": rng.normal(size=150)})
    >>> t = rng.exponential(np.exp(-0.7 * df["x"]))
    >>> df["time"], df["died"] = np.minimum(t, 1.5), (t < 1.5).astype(int)
    >>> fit = sp.bayes_cox("Surv(time, died) ~ x + z", df, draws=2000,
    ...                    burnin=500, seed=1)
    >>> bool(abs(fit.params["x"] - 0.7) < 0.4)
    True
    >>> fit.survival(pd.DataFrame({"x": [0.0], "z": [0.0]}), [1.0]).shape
    (1, 6)

    References
    ----------
    cox1972regression, kalbfleisch1978nonparametric
    """
    from ..core.utils import create_design_matrices
    from ..survival._validate import check_duration_event
    from ..survival.models import _agree, _survival_lhs

    check_mcmc_args(draws, burnin, thin, chains)
    ctl = ChainRun(
        "bayes_cox",
        inits=inits,
        continue_from=continue_from,
        verbose=verbose,
        keep_burnin=keep_burnin,
    )
    if baseline not in ("partial", "piecewise"):
        raise _fail(f"baseline must be 'partial' or 'piecewise'; got {baseline!r}.")
    if ties not in ("efron", "breslow"):
        raise _fail(f"ties must be 'efron' or 'breslow'; got {ties!r}.")
    if baseline == "partial" and (cuts is not None or baseline_prior is not None):
        raise _fail("cuts= and baseline_prior= go with baseline='piecewise'.")
    no_ties = baseline == "piecewise"  # a full likelihood has no risk sets
    refuse_idle(
        "bayes_cox", {"ties": (ties != "efron" and no_ties, "baseline='partial'")}
    )
    plain, ev_name, en_name = _survival_lhs(formula, "bayes_cox")
    event = _agree(event, ev_name, "event", "bayes_cox")
    entry = _agree(entry, en_name, "entry", "bayes_cox")
    if event is None:
        raise _fail(
            "no event indicator.", "Write 'time + event ~ x' or pass event='...'."
        )
    extra = [c for c in (event, entry, strata) if c is not None]
    missing = [c for c in extra if c not in data.columns]
    if missing:
        raise _fail(f"columns {missing} are not in data.")
    # numbered rows: the formula's own missing rows are matched back by label
    frame = data.dropna(subset=extra).reset_index(drop=True)
    y_df, X_df = create_design_matrices(plain, frame)
    if "Intercept" not in X_df.columns:
        raise _fail("the baseline hazard absorbs the constant; drop '- 1'.")
    rows = frame.loc[X_df.index] if len(X_df) < len(frame) else frame
    t = np.asarray(y_df, dtype=float).reshape(-1)
    d = rows[event].to_numpy(dtype=float)
    check_duration_event(pd.Series(t), pd.Series(d), "sp.bayes_cox")
    start = None if entry is None else rows[entry].to_numpy(dtype=float)
    if start is not None and np.any(start >= t):
        raise _fail("a subject enters at or after its exit time.")
    names = [str(c) for c in X_df.columns if c != "Intercept"]
    if not names:
        raise _fail("the formula has no regressor.")
    raw = X_df[[c for c in X_df.columns if c != "Intercept"]].to_numpy(dtype=float)
    mean = raw.mean(axis=0)
    X = raw - mean
    if _matrix_rank(X) < X.shape[1]:
        raise _fail(
            "the regressors are collinear (a constant counts as collinear with the "
            "baseline hazard).",
            "Drop the redundant column.",
        )
    if d.sum() < 1:
        raise DataInsufficient(
            "sp.bayes_cox: no event in the sample.",
            recovery_hint="Check the coding of the event indicator (1 = event).",
        )
    group = rows[strata].to_numpy() if strata is not None else np.zeros(len(t), int)
    default_prior = prior_var is None and np.all(np.asarray(prior_mean) == 0)
    prior = CoefPrior(
        names,
        prior_mean,
        100.0 if prior_var is None else prior_var,
        coef_prior,
        constraints,
        "bayes_cox",
    )
    info: Dict[str, Any] = {
        "baseline": baseline,
        "events": int(d.sum()),
        "strata": strata,
    }
    text: Dict[str, Any] = {"mean": prior.b0, "cov": prior.B0, **prior.describe()}
    lik: Any
    if baseline == "partial":
        info["ties"] = ties
        lik = _Partial(t, d, start, group, ties)
        lik.labels = [s for s in np.unique(group) if np.any(d[group == s] > 0)]
    else:
        if cuts is None:
            cuts = int(np.clip(d.sum() // 10, 1, 10))
        if isinstance(cuts, (int, np.integer)):
            if cuts < 1:
                raise _fail(f"cuts must be a positive number; got {cuts}.")
            at = _default_cuts(t, d, int(cuts))
        else:
            at = np.asarray(cuts, dtype=float)
            if at.ndim != 1 or np.any(np.diff(at) <= 0) or np.any(at <= 0):
                raise _fail("cuts must be positive and increasing.")
        span = t.sum() - (0.0 if start is None else start.sum())
        pr = (0.01, 0.01 * span / d.sum()) if baseline_prior is None else baseline_prior
        shape, rate = (float(v) for v in pr)
        if not (shape > 0 and rate > 0):
            raise _fail("baseline_prior must be two positive numbers.")
        lik = _PiecewiseBaseline(t, d, start, group, at, (shape, rate))
        info["cuts"] = at.tolist()
        text["baseline"] = f"gamma(shape={shape:g}, rate={rate:g}) per interval"
    mdl = _CoxModel(t, X, names, prior, tune, lik)
    mdl.x_mean = mean
    res: BayesCoxResult = run_model(
        ctl,
        mdl,
        {
            "t": t,
            "d": d,
            "X": X,
            "entry": np.zeros(0) if start is None else start,
            "group": pd.factorize(group)[0],
            "settings": [baseline, ties, str(info.get("cuts")), str(text), str(tune)],
        },
        cls=BayesCoxResult,
        model="cox",
        formula=formula,
        prior=text,
        info=info,
        draws=draws,
        burnin=burnin,
        thin=thin,
        chains=chains,
        seed=seed,
        level=level,
    )
    res._design_info = getattr(X_df, "design_info", None)
    _warn_mixing(res, "rwm")
    if default_prior and coef_prior is None:
        note_default_prior(
            res.diagnostics_info["warnings"],
            names,
            res.params.to_numpy(),
            res.std_errors.to_numpy(),
            prior.b0,
            np.sqrt(np.diag(prior.B0)),
            advice="Set prior_var= to match the scale of these regressors, or "
            "rescale them.",
            stacklevel=3,
        )
    return res
