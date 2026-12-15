"""
Bayesian conditional (McFadden) logit: ``sp.bayes_clogit``.

One of several alternatives is chosen in every case and the utility of an
alternative is linear in its own attributes, in case characteristics with
one coefficient per alternative, and in alternative constants. The
likelihood is globally concave, so the posterior under a normal prior is
close to its Laplace approximation and an independence Metropolis sampler
built on that approximation moves almost freely (Rossi, Allenby and
McCulloch 2005, chapter 3).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import linalg, special

from .._frame_input import accepts_frames
from .._input_validation import check_columns
from ..exceptions import DataInsufficient, MethodIncompatibility
from ..output._lineage import records_provenance
from ._assemble import assemble
from ._chains import ChainRun
from ._core import (
    check_mcmc_args,
    is_default,
    log_mvnorm,
    metropolis_mixture,
    normal_prior,
    note_default_prior,
    spawn_rngs,
)
from .regress import BayesRegressResult


def as_names(value: Union[str, Sequence[str], None]) -> List[str]:
    if value is None:
        return []
    return [value] if isinstance(value, str) else [str(v) for v in value]


def choice_arrays(
    data: pd.DataFrame,
    y: str,
    x: Union[str, Sequence[str], None],
    case_vars: Union[str, Sequence[str], None],
    chid: Optional[str],
    alt: Optional[str],
    base: Any,
    constants: bool,
    who: str,
    extra: Sequence[str] = (),
) -> Any:
    """Validated choice data in ``cases x alternatives`` arrays."""
    from ..regression._choice_data import prepare_choice

    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            f"sp.{who}: data must be a pandas DataFrame; got {type(data).__name__}."
        )
    if chid is None or alt is None:
        raise MethodIncompatibility(
            f"sp.{who}: chid= (case identifier) and alt= (alternatives variable) "
            "are required.",
            recovery_hint="The data are in long form, one row per case and "
            "alternative.",
        )
    check_columns(
        data,
        {"y": y, "chid": chid, "alt": alt, "x": as_names(x)},
        function=f"sp.{who}",
    )
    complete = data
    if extra:
        complete = data.loc[data[list(extra)].notna().all(axis=1)]
    return prepare_choice(
        complete,
        y,
        as_names(x),
        chid,
        alt,
        as_names(case_vars) or None,
        base,
        bool(constants),
        None,
        f"sp.{who}",
    )


class ConditionalLogitModel:
    """Conditional logit with a normal prior on the coefficients."""

    name = "clogit"
    exact_continuation = False

    def __init__(
        self,
        X: np.ndarray,
        present: np.ndarray,
        chosen: np.ndarray,
        names: Sequence[str],
        prior_mean: Any,
        prior_var: Any,
    ) -> None:
        self.n, self.J, self.k = X.shape
        self.xnames = [str(c) for c in names]
        self.present = present
        self.chosen = chosen
        # utilities relative to the chosen alternative: the log likelihood
        # of a case is minus the log of the sum of their exponentials
        own = X[np.arange(self.n), chosen]
        self.diff = X - own[:, None, :]
        self._flat = self.diff[present]
        self._case = np.repeat(np.arange(self.n), present.sum(axis=1))
        self._starts = np.flatnonzero(np.r_[True, np.diff(self._case) > 0])
        self.b0, self.B0, self.B0inv = normal_prior(
            self.k, prior_mean, prior_var, self.xnames
        )
        self._mode: Optional[Tuple[np.ndarray, np.ndarray]] = None

    def to_u(self, draws: np.ndarray) -> np.ndarray:
        return np.asarray(draws, dtype=float)

    def log_lik(self, beta: np.ndarray) -> float:
        v = self._flat @ beta
        top = np.maximum.reduceat(v, self._starts)
        s = np.add.reduceat(np.exp(v - top[self._case]), self._starts)
        return float(-(top + np.log(s)).sum())

    def log_kernel(self, beta: np.ndarray) -> float:
        val = self.log_lik(beta) + log_mvnorm(beta, self.b0, self.B0)
        return val if np.isfinite(val) else -np.inf

    def _derivatives(self, beta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        v = self._flat @ beta
        top = np.maximum.reduceat(v, self._starts)
        e = np.exp(v - top[self._case])
        p = e / np.add.reduceat(e, self._starts)[self._case]
        pX = self._flat * p[:, None]
        mean = np.add.reduceat(pX, self._starts, axis=0)
        grad = -mean.sum(axis=0) - self.B0inv @ (beta - self.b0)
        return grad, self._flat.T @ pX - mean.T @ mean + self.B0inv

    def mode(self) -> Tuple[np.ndarray, np.ndarray]:
        """Posterior mode and Laplace covariance, by Newton steps with
        halving (the log posterior is concave)."""
        if self._mode is None:
            beta = self.b0.copy()
            f = self.log_kernel(beta)
            for _ in range(200):
                grad, info = self._derivatives(beta)
                step = linalg.solve(info, grad, assume_a="pos")
                t = 1.0
                while t > 1e-10:
                    new = self.log_kernel(beta + t * step)
                    if new >= f:
                        break
                    t *= 0.5
                beta = beta + t * step
                done = float(np.abs(grad @ step)) < 1e-18 + 1e-16 * abs(f)
                f = max(new, f)
                if done:
                    break
            info = self._derivatives(beta)[1]
            cov = linalg.inv(info)
            self._mode = (beta, 0.5 * (cov + cov.T))
        return self._mode


def choice_probabilities(
    X: np.ndarray, present: np.ndarray, draws: np.ndarray
) -> np.ndarray:
    """``draws x cases x alternatives``; zero where not available."""
    eta = np.einsum("njk,sk->snj", X, draws)
    eta = np.where(present[None, :, :], eta, -np.inf)
    return np.asarray(special.softmax(eta, axis=2))


@dataclass
class BayesChoiceResult(BayesRegressResult):
    """Posterior of a choice model fitted by :func:`bayes_clogit`.

    Everything of :class:`BayesRegressResult`; ``predict`` and
    ``posterior_epred`` return the choice probability of every row of a
    long-format data set, and ``log_lik`` the log probability of every
    case's choice (the input of ``sp.loo`` and ``sp.waic``).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame({"case": np.repeat(np.arange(200), 3),
    ...                   "alt": np.tile(["a", "b", "c"], 200),
    ...                   "price": rng.normal(size=600)})
    >>> u = -d["price"] + rng.gumbel(size=600)
    >>> d["pick"] = (u == u.groupby(d["case"]).transform("max")).astype(int)
    >>> fit = sp.bayes_clogit(d, "pick", "price", chid="case", alt="alt",
    ...                       draws=1000, burnin=200, seed=1)
    >>> isinstance(fit, sp.BayesChoiceResult)
    True
    >>> p = fit.predict()
    >>> bool(np.allclose(p.groupby(d["case"]).sum(), 1.0))
    True
    """

    _choice: Any = field(default=None, repr=False)

    def _arrays(
        self, data: Optional[pd.DataFrame], need_choice: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any, Any]:
        """Design, availability, case and alternative codes of the rows, the
        row labels and the chosen alternative."""
        from ..regression._choice_data import to_cube
        from ..regression._choice_design import build_choice_columns

        c = self._choice
        if data is None:
            return c.X, c.present, c.case_code, c.alt_code, c.frame.index, c.chosen
        st = c.state
        need = [st["group"], st["alt"], *st["alt_vars"], *st["case_vars"]]
        if need_choice:
            need.append(st["y"])
        check_columns(data, {"new data": need}, function="predict")
        if data[need].isna().any().any():
            raise MethodIncompatibility(
                "The new data have missing values in the model's columns.",
                recovery_hint="Drop or fill those rows; a whole choice set is "
                "needed to predict its probabilities.",
            )
        position = {lev: j for j, lev in enumerate(st["levels"])}
        alt_code = data[st["alt"]].map(position)
        if alt_code.isna().any():
            raise MethodIncompatibility(
                "The new data have alternatives the model was not fitted to; "
                f"known alternatives: {list(position)}."
            )
        at = alt_code.to_numpy(dtype=int)
        case = pd.factorize(data[st["group"]])[0]
        n, J = int(case.max()) + 1, len(position)
        if pd.DataFrame({"c": case, "a": at}).duplicated().any():
            raise MethodIncompatibility(
                "An alternative appears twice within a case of the new data."
            )
        X = build_choice_columns(data, st)[0]
        cube = to_cube(X, case, at, n, J)
        present = np.zeros((n, J), bool)
        present[case, at] = True
        chosen = None
        if need_choice:
            pick = data[st["y"]].to_numpy(dtype=float) == 1.0
            if not np.array_equal(np.bincount(case[pick], minlength=n), np.ones(n)):
                raise MethodIncompatibility(
                    "Every case of the new data needs exactly one choice."
                )
            chosen = np.zeros(n, int)
            chosen[case[pick]] = at[pick]
        return cube, present, case, at, data.index, chosen

    def posterior_linpred(
        self, data: Optional[pd.DataFrame] = None, index: Optional[Any] = None
    ) -> np.ndarray:
        """Draws of the utility index of every row (one column per row)."""
        X, _, case, at, _, _ = self._arrays(data)
        return np.asarray(self._coef_draws(index) @ X[case, at].T)

    def _coef_draws(self, index: Optional[Any]) -> np.ndarray:
        return self._draw_rows(index)[:, : len(self._choice.names)]

    def posterior_epred(
        self, data: Optional[pd.DataFrame] = None, index: Optional[Any] = None
    ) -> np.ndarray:
        """Draws of the choice probability of every row."""
        X, present, case, at, _, _ = self._arrays(data)
        return choice_probabilities(X, present, self._coef_draws(index))[:, case, at]

    def log_lik(
        self, data: Optional[pd.DataFrame] = None, index: Optional[Any] = None
    ) -> np.ndarray:
        """Log probability of the observed choice: draws by cases."""
        X, present, _, _, _, chosen = self._arrays(data, need_choice=True)
        eta = np.einsum("njk,sk->snj", X, self._coef_draws(index))
        eta = np.where(present[None, :, :], eta, -np.inf)
        own = eta[:, np.arange(len(chosen)), chosen]
        return np.asarray(own - special.logsumexp(eta, axis=2))

    @accepts_frames
    def predict(
        self,
        data: Optional[pd.DataFrame] = None,
        what: str = "mean",
        level: Optional[float] = None,
    ) -> Union[pd.Series, pd.DataFrame, np.ndarray]:
        """Posterior of the choice probability of every row of ``data``.

        Parameters
        ----------
        data : DataFrame, optional
            New long-format data with whole choice sets; the estimation
            sample when omitted. The probabilities sum to one in a case.
        what : {'mean', 'interval', 'linear', 'draws'}
            Posterior mean probability, the mean with its credible
            interval, the mean utility index, or the matrix of draws.
        level : float, optional
            Mass of the interval.
        """
        labels = self._arrays(data)[4]
        if what == "linear":
            return pd.Series(self.posterior_linpred(data).mean(axis=0), index=labels)
        if what not in ("mean", "interval", "draws"):
            raise MethodIncompatibility(
                "what must be 'mean', 'interval', 'linear' or 'draws'; got "
                f"{what!r}."
            )
        p = self.posterior_epred(data)
        if what == "draws":
            return p
        if what == "mean":
            return pd.Series(p.mean(axis=0), index=labels, name="probability")
        level = self.level if level is None else level
        lo = (1.0 - level) / 2.0
        return pd.DataFrame(
            {
                "mean": p.mean(axis=0),
                "lower": np.quantile(p, lo, axis=0),
                "upper": np.quantile(p, 1.0 - lo, axis=0),
            },
            index=labels,
        )


@records_provenance("sp.bayes_clogit", record_defaults=("seed",))
def bayes_clogit(
    data: pd.DataFrame,
    y: str,
    x: Union[str, Sequence[str], None] = None,
    case_vars: Union[str, Sequence[str], None] = None,
    chid: Optional[str] = None,
    alt: Optional[str] = None,
    base: Any = None,
    constants: bool = True,
    prior_mean: Any = 0.0,
    prior_var: Any = 100.0,
    draws: int = 10000,
    burnin: int = 1000,
    thin: int = 1,
    chains: int = 1,
    seed: Optional[int] = None,
    level: float = 0.95,
    inits: Any = None,
    continue_from: Any = None,
    verbose: bool = False,
    keep_burnin: bool = False,
) -> BayesChoiceResult:
    """Bayesian conditional logit with alternative-specific variables.

    The probability that case ``i`` chooses alternative ``j`` is
    ``exp(v_ij) / sum_l exp(v_il)`` with ``v_ij`` linear in attributes of
    the alternative (price), in characteristics of the case with one
    coefficient per alternative (income) and in alternative constants. The
    Bayesian counterpart of :func:`statspai.clogit`; R
    ``bayesm::rmnlIndepMetrop`` and Stata ``bayes: clogit``.

    Parameters
    ----------
    data : DataFrame
        Long form: one row per case and alternative. Rows with a missing
        value are dropped; cases left without exactly one choice are
        dropped with a warning. Choice sets may differ between cases.
    y : str
        1 for the chosen alternative, 0 otherwise.
    x : str or list of str, optional
        Variables that vary over the alternatives, one coefficient each.
    case_vars : str or list of str, optional
        Variables that are constant within a case, one coefficient per
        alternative but the base (``<alt>:<var>``).
    chid : str
        Case identifier.
    alt : str
        Column naming the alternatives.
    base : optional
        Base alternative; the first in sorted order by default.
    constants : bool, default True
        A constant for every alternative but the base.
    prior_mean, prior_var
        Normal prior of the coefficients (scalar, vector or matrix, as in
        :func:`statspai.bayes_regress`). Default mean 0 and variance 100,
        the default of ``bayesm``.
    draws, burnin, thin, chains, seed, level
        As in :func:`statspai.bayes_regress`.
    inits : dict, list of dicts or array, optional
        Starting values of every coefficient, for all chains or one set
        per chain.
    continue_from : BayesChoiceResult, optional
        Extend the chains of an earlier ``bayes_clogit`` fit of the same
        data, prior and settings. The sampler draws the proposals of a run
        in one block, so a continued chain is reproducible and valid but
        not identical to one longer run.
    verbose : bool, default False
        Print a line when each chain starts and ends.
    keep_burnin : bool, default False
        Keep the burn-in iterations in ``result.burnin_draws``.

    Returns
    -------
    BayesChoiceResult
        ``predict()`` gives choice probabilities, ``log_lik()`` feeds
        ``sp.loo``, and ``log_marginal_likelihood()`` the marginal
        likelihood for Bayes factors.

    Notes
    -----
    Four proposals in five come from a Student-t centred at the posterior
    mode with the Laplace covariance, one in five from a random walk with
    the same shape; each kernel leaves the posterior invariant.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame({"case": np.repeat(np.arange(300), 3),
    ...                   "alt": np.tile(["bus", "car", "train"], 300),
    ...                   "cost": rng.normal(size=900)})
    >>> u = -1.0 * d["cost"] + 0.5 * (d["alt"] == "car") + rng.gumbel(size=900)
    >>> d["choice"] = (u == u.groupby(d["case"]).transform("max")).astype(int)
    >>> fit = sp.bayes_clogit(d, "choice", "cost", chid="case", alt="alt",
    ...                       draws=2000, burnin=300, seed=1)
    >>> list(fit.params.index)
    ['cost', 'car:Intercept', 'train:Intercept']
    >>> bool(fit.prob("cost < 0") > 0.99)
    True

    References
    ----------
    [@rossi2005bayesian], [@mcfadden1974conditional]
    """
    check_mcmc_args(draws, burnin, thin, chains)
    ctl = ChainRun(
        "bayes_clogit",
        inits=inits,
        continue_from=continue_from,
        verbose=verbose,
        keep_burnin=keep_burnin,
    )
    if not 0.0 < level < 1.0:
        raise MethodIncompatibility(f"level must be in (0, 1); got {level}.")
    c = choice_arrays(data, y, x, case_vars, chid, alt, base, constants, "bayes_clogit")
    mdl = ConditionalLogitModel(
        c.X, c.present, c.chosen, c.names, prior_mean, prior_var
    )
    if mdl.n <= mdl.k:
        raise DataInsufficient(
            f"sp.bayes_clogit: {mdl.n} cases for {mdl.k} coefficients."
        )
    ctl.setup(
        {
            "X": c.X,
            "present": c.present,
            "chosen": c.chosen,
            "names": mdl.xnames,
            "b0": mdl.b0,
            "B0": mdl.B0,
        },
        chains=chains,
        thin=thin,
        burnin=burnin,
        draws=draws,
        seed=seed,
        default_burnin=1000,
        make_rngs=lambda m: spawn_rngs(seed, m),
        exact=False,
        init_names=mdl.xnames,
    )
    mode, cov = mdl.mode()
    pieces, accept, accept_ind = [], [], []
    for ch in range(ctl.chains):
        ctl.begin(ch)
        rng = ctl.rngs[ch]
        start = ctl.starts[ch]
        if start is None:
            start = mode.copy()
            if ctl.chains > 1:
                start = rng.multivariate_normal(mode, 4.0 * cov, method="svd")
        start = np.asarray(start, dtype=float)
        out, rw, ind = metropolis_mixture(
            rng, mdl.log_kernel, start, mode, cov, 2.38 / np.sqrt(mdl.k), ctl.n_iter
        )
        kept = out[ctl.burnin :: ctl.thin]
        pieces.append(kept)
        accept.append(rw)
        accept_ind.append(ind)
        ctl.end(ch, out[-1].copy(), start=start, burn=out[: ctl.burnin], accept=rw)
    info: Dict[str, Any] = {
        "n_cases": int(mdl.n),
        "alternatives": [str(v) for v in c.levels],
        "base": str(c.state["base"]),
        "posterior_mode": {a: float(b) for a, b in zip(mdl.xnames, mode)},
        "citation_keys": ["rossi2005bayesian"],
    }
    res: BayesChoiceResult = assemble(
        BayesChoiceResult,
        ctl,
        pieces,
        mdl.xnames,
        level=level,
        burnin=burnin,
        info=info,
        model="clogit",
        formula=f"{y} ~ " + " + ".join(mdl.xnames),
        n_obs=int(mdl.n),
        sampler="independence and random-walk Metropolis at the posterior mode",
        acceptance_rate=float(np.mean(accept)),
        prior={
            "coefficients": "normal",
            "prior_mean": prior_mean,
            "prior_var": prior_var,
        },
        _model=mdl,
        _extras={"independence_accept": float(np.mean(accept_ind))},
        _choice=c,
    )
    object.__setattr__(res, "_citation_keys", ("rossi2005bayesian",))
    if is_default(prior_mean, 0.0) and is_default(prior_var, 100.0):
        note_default_prior(
            res.diagnostics_info["warnings"],
            mdl.xnames,
            res.table["mean"].to_numpy(),
            res.table["sd"].to_numpy(),
            mdl.b0,
            np.sqrt(np.diag(mdl.B0)),
        )
    return res


__all__ = ["BayesChoiceResult", "bayes_clogit"]
