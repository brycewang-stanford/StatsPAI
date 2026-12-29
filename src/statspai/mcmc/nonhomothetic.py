"""
Non-homothetic logit: ``sp.bayes_nhlogit``.

Brands are discrete alternatives whose marginal value changes with the
utility attained, so a buyer who spends more moves to the better brands
instead of buying more of the same (Rossi, Allenby and McCulloch 2005,
section 4.4; R ``bayesm::llnhlogit``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import linalg, optimize, special

from .._input_validation import check_columns
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import ConvergenceFailure, DataInsufficient, MethodIncompatibility
from ..output._lineage import records_provenance
from ._assemble import assemble
from ._chains import ChainRun
from ._core import check_mcmc_args, log_mvnorm, numerical_hessian, spawn_rngs
from ._hmc import hmc_chain, hmc_state
from .choice import BayesChoiceResult, as_names, choice_arrays


def attainable_utility(
    alpha: np.ndarray, kappa: np.ndarray, log_exp: np.ndarray, log_price: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """``ln u`` and ``w = exp(kappa) u``, where ``u`` solves
    ``ln u + exp(kappa) u = alpha + ln E - ln p``: ``w`` is the Wright
    omega function of ``kappa + alpha + ln E - ln p``."""
    c = alpha + log_exp[:, None] - log_price
    w = np.real(special.wrightomega(c + kappa))
    return c - w, w


_KERNEL: Dict[str, Any] = {}


def _value_grad_py(
    alpha: np.ndarray,
    kappa: np.ndarray,
    log_exp: np.ndarray,
    tau: float,
    lp: np.ndarray,
    present: np.ndarray,
    chosen: np.ndarray,
    E: np.ndarray,
    ga: np.ndarray,
    gk: np.ndarray,
    gg: np.ndarray,
) -> Tuple[float, float]:
    """Log likelihood and its derivative in ``ln tau``; the derivatives in
    ``alpha``, ``kappa`` and ``gamma`` are added to ``ga``, ``gk``, ``gg``."""
    n, J = lp.shape
    lnu = np.empty(J)
    w = np.empty(J)
    e = np.empty(J)
    total, gt = 0.0, 0.0
    for i in range(n):
        top = -np.inf
        for j in range(J):
            if not present[i, j]:
                continue
            c = alpha[j] + log_exp[i] - lp[i, j]
            z = c + kappa[j]
            # ln w solves ln w + w = z: Newton on a convex function
            s = z if z < -1.0 else (np.log(z) if z > 2.0 else 0.5 * (z - 1.0))
            for _ in range(50):
                es = np.exp(s)
                d = (s + es - z) / (1.0 + es)
                s -= d
                if abs(d) < 1e-14 * max(1.0, abs(s)):
                    break
            w[j] = np.exp(s)
            lnu[j] = c - w[j]
            top = max(top, tau * lnu[j])
        total_e = 0.0
        for j in range(J):
            if present[i, j]:
                e[j] = np.exp(tau * lnu[j] - top)
                total_e += e[j]
        at = chosen[i]
        total += tau * lnu[at] - top - np.log(total_e)
        row = 0.0
        for j in range(J):
            if not present[i, j]:
                continue
            r = (1.0 if j == at else 0.0) - e[j] / total_e
            slope = tau * r / (1.0 + w[j])
            ga[j] += slope
            gk[j] -= slope * w[j]
            row += slope
            gt += tau * r * lnu[j]
        for q in range(E.shape[1]):
            gg[q] += row * E[i, q]
    return total, gt


def _kernel() -> Any:
    if not _KERNEL:
        from numba import njit

        _KERNEL["f"] = njit(cache=True)(_value_grad_py)
    return _KERNEL["f"]


class NonhomotheticModel:
    """Likelihood and prior; the sampling scale is
    ``(alpha_2.., kappa*_1.., gamma, ln tau)``."""

    name = "nhlogit"
    exact_continuation = True

    def __init__(
        self,
        log_price: np.ndarray,
        present: np.ndarray,
        chosen: np.ndarray,
        E: np.ndarray,
        base: int,
        names: Sequence[str],
        mean: np.ndarray,
        var: np.ndarray,
    ) -> None:
        self.lp = np.ascontiguousarray(log_price, dtype=float)
        self.present = np.ascontiguousarray(present)
        self.chosen = np.asarray(chosen, np.int64)
        self.E = np.ascontiguousarray(E, dtype=float)
        self.n, self.J = log_price.shape
        self.d = E.shape[1]
        self.k = 2 * self.J + self.d
        self.free = [j for j in range(self.J) if j != base]
        self.xnames = list(names)
        self.b0, self.B0 = mean, np.diag(var)
        self.prec = 1.0 / var

    def to_u(self, draws: np.ndarray) -> np.ndarray:
        out = np.array(draws, dtype=float)
        out[..., -1] = np.log(out[..., -1])
        return out

    def split(self, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        J = self.J
        alpha = np.zeros(J)
        alpha[self.free] = u[: J - 1]
        return alpha, u[J - 1 : 2 * J - 1], u[2 * J - 1 : -1], float(np.exp(u[-1]))

    def value_and_grad(self, u: np.ndarray) -> Tuple[float, np.ndarray]:
        alpha, kappa, gamma, tau = self.split(u)
        J = self.J
        ga, gk, gg = np.zeros(J), np.zeros(J), np.zeros(self.d)
        ll, gt = _kernel()(
            alpha,
            np.ascontiguousarray(kappa),
            self.E @ gamma,
            tau,
            self.lp,
            self.present,
            self.chosen,
            self.E,
            ga,
            gk,
            gg,
        )
        return float(ll), np.concatenate([ga[self.free], gk, gg, [gt]])

    def log_lik(self, u: np.ndarray) -> float:
        with np.errstate(over="ignore", invalid="ignore"):
            return self.value_and_grad(u)[0]

    def log_kernel(self, u: np.ndarray) -> float:
        val = self.log_lik(u) + log_mvnorm(u, self.b0, self.B0)
        return val if np.isfinite(val) else -np.inf

    def density(self, u: np.ndarray) -> Tuple[float, np.ndarray]:
        """Log posterior kernel and its gradient."""
        with np.errstate(over="ignore", invalid="ignore"):
            ll, g = self.value_and_grad(u)
        dev = u - self.b0
        ll -= 0.5 * float(dev @ (self.prec * dev))
        if not np.isfinite(ll):
            return -np.inf, np.zeros(self.k)
        return ll, g - self.prec * dev

    def maximise(self, penalised: bool) -> Tuple[np.ndarray, float]:
        """Posterior mode, or the maximum of the likelihood, from several
        starting values."""

        def f(u: np.ndarray) -> Tuple[float, np.ndarray]:
            if penalised:
                ll, g = self.density(u)
            else:
                with np.errstate(over="ignore", invalid="ignore"):
                    ll, g = self.value_and_grad(u)
            return (-ll, -g) if np.isfinite(ll) else (1e300, np.zeros(self.k))

        best: Any = None
        for level in (0.0, -2.0, 2.0):
            start = np.zeros(self.k)
            start[self.J - 1 : 2 * self.J - 1] = level
            fit = optimize.minimize(f, start, jac=True, method="BFGS")
            fit = optimize.minimize(
                f, fit.x, jac=True, method="BFGS", options={"gtol": 1e-8}
            )
            if best is None or fit.fun < best.fun - 1e-9:
                best = fit
        if not np.isfinite(best.fun) or best.fun >= 1e299:
            raise ConvergenceFailure(
                "sp.bayes_nhlogit: no maximum of the likelihood was found.",
                recovery_hint="Check the prices, and centre or rescale the "
                "expenditure variables.",
            )
        return np.asarray(best.x), -float(best.fun)


@dataclass
class _NonhomotheticResult(BayesChoiceResult):
    """Choice probabilities of a non-homothetic logit."""

    _nh: Any = field(default=None, repr=False)

    def _eta(
        self, data: Optional[pd.DataFrame], index: Any, need_choice: bool = False
    ) -> Tuple[Any, ...]:
        X, present, case, at, _, chosen = self._arrays(data, need_choice)
        nh = self._nh
        mdl: NonhomotheticModel = nh["model"]
        if data is None:
            E = mdl.E
        else:
            check_columns(data, {"new data": nh["expenditure"]}, function="predict")
            E = data[nh["expenditure"]].groupby(case).first().to_numpy(float)
        price = X[:, :, 0]
        if (price[present] <= 0).any():
            raise MethodIncompatibility("Prices must be positive.")
        lp = np.log(np.where(present, price, 1.0))
        draws = mdl.to_u(self._draw_rows(index))
        out = np.empty((len(draws), *lp.shape))
        for s, u in enumerate(draws):
            alpha, kappa, gamma, tau = mdl.split(u)
            out[s] = tau * attainable_utility(alpha, kappa, E @ gamma, lp)[0]
        return np.where(present[None], out, -np.inf), case, at, chosen

    def posterior_linpred(
        self, data: Optional[pd.DataFrame] = None, index: Optional[Any] = None
    ) -> np.ndarray:
        """Draws of ``tau ln u`` of every row."""
        eta, case, at, _ = self._eta(data, index)
        return np.asarray(eta[:, case, at])

    def posterior_epred(
        self, data: Optional[pd.DataFrame] = None, index: Optional[Any] = None
    ) -> np.ndarray:
        """Draws of the choice probability of every row."""
        eta, case, at, _ = self._eta(data, index)
        return np.asarray(special.softmax(eta, axis=2)[:, case, at])

    def log_lik(
        self, data: Optional[pd.DataFrame] = None, index: Optional[Any] = None
    ) -> np.ndarray:
        """Log probability of the observed choice: draws by cases."""
        eta, _, _, chosen = self._eta(data, index, need_choice=True)
        own = eta[:, np.arange(len(chosen)), chosen]
        return np.asarray(own - special.logsumexp(eta, axis=2))


@records_provenance("sp.bayes_nhlogit", record_defaults=("seed",))
def bayes_nhlogit(
    data: pd.DataFrame,
    y: str,
    price: str,
    expenditure: Union[str, Sequence[str]],
    chid: Optional[str] = None,
    alt: Optional[str] = None,
    base: Any = None,
    prior_mean: float = 0.0,
    prior_var: float = 100.0,
    kappa_prior: Tuple[float, float] = (0.0, 10.0),
    log_tau_prior: Tuple[float, float] = (0.0, 10.0),
    draws: int = 4000,
    burnin: int = 1000,
    thin: int = 1,
    chains: int = 1,
    seed: Optional[int] = None,
    level: float = 0.95,
    continue_from: Any = None,
    verbose: bool = False,
    keep_burnin: bool = False,
) -> BayesChoiceResult:
    """Non-homothetic logit: demand for brands when buyers trade up.

    In an ordinary logit the ratio of two brands' shares does not depend
    on how much is spent. Here the marginal value of brand ``j`` falls
    with attained utility at the rate ``exp(kappa_j)``,
    ``psi_j(u) = exp(alpha_j - exp(kappa_j) u)``, so as expenditure ``E``
    grows demand moves to the brands with a low ``kappa_j``. Utility
    ``u_j`` solves ``u = psi_j(u) E / p_j``, ``ln E = x' gamma``, and the
    probability of brand ``j`` is proportional to ``u_j ** tau``. The
    likelihood is that of R ``bayesm::llnhlogit``.

    Parameters
    ----------
    data : DataFrame
        Long form: one row per case and brand.
    y : str
        1 for the brand bought, 0 otherwise.
    price : str
        Price of the brand (positive, not in logs).
    expenditure : str or list of str
        Variables of the buyer or occasion that predict log expenditure,
        constant within a case.
    chid, alt : str
        Case identifier and the column naming the brands.
    base : optional
        Brand whose ``alpha`` is zero; the first in sorted order by
        default.
    prior_mean, prior_var
        Normal prior of every ``alpha`` and ``gamma``.
    kappa_prior : (mean, variance)
        Normal prior of every ``kappa_j``. As ``kappa_j`` falls the
        likelihood flattens out at the homothetic logit, so this prior
        bounds the posterior there.
    log_tau_prior : (mean, variance)
        Normal prior of ``ln tau``.
    draws, burnin, thin, chains, seed, level
        As in :func:`statspai.bayes_regress`.
    continue_from : BayesChoiceResult, optional
        Extend the chains of an earlier fit of the same data and prior;
        equal, draw for draw, to one longer run.
    verbose : bool, default False
        Print a line when each chain starts and ends.
    keep_burnin : bool, default False
        Keep the burn-in iterations in ``result.burnin_draws``.

    Returns
    -------
    BayesChoiceResult
        Parameters ``alpha:<brand>``, ``kappa:<brand>``, ``lnE:<x>`` and
        ``tau``; ``predict()`` gives choice probabilities.
        ``model_info['mle']`` has the maximum likelihood estimates,
        standard errors and log likelihood.

    Notes
    -----
    Adding a constant to every ``alpha`` and subtracting it from every
    ``kappa``, or from the constant of ``ln E``, leaves the probabilities
    unchanged. ``alpha`` of the base brand is therefore zero and ``ln E``
    has no constant; ``bayesm`` leaves these choices to the user.

    The posterior can have a second mode, with the order of the ``kappa_j``
    and the sign of the expenditure coefficient reversed. The chains start
    at the highest mode found from three starting values and will hardly ever
    move to the other one, whose mass is negligible unless the data say
    little about ``kappa``.

    .. versionchanged:: 1.61.0
        One trajectory in five runs with a shorter step. A chain could
        repeat one point in the tail of the posterior for hundreds of
        iterations, with a low effective sample size in the summary.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 600
    >>> d = pd.DataFrame({"trip": np.repeat(np.arange(n), 2),
    ...                   "brand": np.tile(["premium", "value"], n),
    ...                   "income": np.repeat(rng.normal(size=n), 2)})
    >>> d["price"] = np.exp(0.3 * rng.normal(size=2 * n)
    ...                     + 0.5 * (d["brand"] == "premium"))
    >>> from scipy.special import wrightomega
    >>> k = np.where(d["brand"] == "premium", -1.5, 0.5)
    >>> c = np.where(d["brand"] == "premium", 0.0, 1.0)
    >>> c = c + 1.0 * d["income"] - np.log(d["price"])
    >>> v = 3.0 * (c - wrightomega(c + k)) + rng.gumbel(size=2 * n)
    >>> d["buy"] = (v == v.groupby(d["trip"]).transform("max")).astype(int)
    >>> fit = sp.bayes_nhlogit(d, "buy", "price", "income", chid="trip",
    ...                        alt="brand", draws=1000, burnin=500, seed=1)
    >>> list(fit.params.index)
    ['alpha:value', 'kappa:premium', 'kappa:value', 'lnE:income', 'tau']
    >>> bool(fit.params["kappa:premium"] < fit.params["kappa:value"])
    True

    References
    ----------
    [@rossi2005bayesian]
    """
    check_mcmc_args(draws, burnin, thin, chains)
    who = "bayes_nhlogit"
    ctl = ChainRun(
        who, continue_from=continue_from, verbose=verbose, keep_burnin=keep_burnin
    )
    if not 0.0 < level < 1.0:
        raise MethodIncompatibility(f"level must be in (0, 1); got {level}.")
    ex = as_names(expenditure)
    if not ex:
        raise MethodIncompatibility(
            f"sp.{who}: expenditure= must name at least one variable; without "
            "variation in expenditure kappa is not identified.",
            recovery_hint="Use sp.bayes_clogit with the log price for an "
            "ordinary logit.",
        )
    if isinstance(data, pd.DataFrame):
        check_columns(data, {"expenditure": ex}, function=f"sp.{who}")
    c = choice_arrays(data, y, [price], None, chid, alt, base, True, who, ex)
    p_cube = c.X[:, :, 0]
    if (p_cube[c.present] <= 0).any():
        raise MethodIncompatibility(
            f"sp.{who}: {price!r} must be positive.",
            recovery_hint="Pass the price itself, not its logarithm.",
        )
    log_price = np.log(np.where(c.present, p_cube, 1.0))
    g = data.dropna(subset=ex).groupby(chid)[ex]
    if (g.nunique() > 1).any().any():
        raise MethodIncompatibility(
            f"sp.{who}: the expenditure variables must be constant within {chid!r}."
        )
    cases = np.sort(c.frame[chid].unique())
    E = g.first().reindex(cases).to_numpy(dtype=float)
    if _matrix_rank(np.column_stack([np.ones(len(E)), E])) <= E.shape[1]:
        raise MethodIncompatibility(
            f"sp.{who}: the expenditure variables are constant or collinear; "
            "a constant of ln E is not identified."
        )
    J = len(c.levels)
    b_at = c.levels.index(c.state["base"])
    names: List[str] = [f"alpha:{v}" for j, v in enumerate(c.levels) if j != b_at]
    names += [f"kappa:{v}" for v in c.levels] + [f"lnE:{v}" for v in ex] + ["tau"]
    k = len(names)
    mean, var = np.full(k, float(prior_mean)), np.full(k, float(prior_var))
    mean[J - 1 : 2 * J - 1], var[J - 1 : 2 * J - 1] = kappa_prior
    mean[-1], var[-1] = log_tau_prior
    if not (var > 0).all():
        raise MethodIncompatibility(f"sp.{who}: prior variances must be positive.")
    mdl = NonhomotheticModel(log_price, c.present, c.chosen, E, b_at, names, mean, var)
    if mdl.n <= k:
        raise DataInsufficient(f"sp.{who}: {mdl.n} cases for {k} parameters.")
    mode, _ = mdl.maximise(penalised=True)
    info_mat = -numerical_hessian(mdl.log_kernel, mode, 1e-4)
    vals, vecs = linalg.eigh(0.5 * (info_mat + info_mat.T))
    vals = np.maximum(vals, 0.1 * mdl.prec.min())
    cov = (vecs / vals) @ vecs.T
    mle, loglik = mdl.maximise(penalised=False)
    hess = -numerical_hessian(mdl.log_lik, mle, 1e-4)
    try:
        linalg.cholesky(hess)
        se = np.sqrt(np.diag(linalg.inv(hess)))
    except linalg.LinAlgError:
        se = np.full(k, np.nan)
    est = mle.copy()
    est[-1] = np.exp(est[-1])
    se[-1] *= est[-1]

    def natural(rows: np.ndarray) -> np.ndarray:
        out = np.array(rows, dtype=float)
        out[..., -1] = np.exp(out[..., -1])
        return out

    ctl.setup(
        {
            "log_price": log_price,
            "present": c.present,
            "chosen": c.chosen,
            "E": E,
            "names": names,
            "mean": mean,
            "var": var,
        },
        chains=chains,
        thin=thin,
        burnin=burnin,
        draws=draws,
        seed=seed,
        default_burnin=1000,
        make_rngs=lambda m: spawn_rngs(seed, m),
        exact=True,
    )
    pieces, accept = [], []
    for ch in range(ctl.chains):
        ctl.begin(ch)
        rng = ctl.rngs[ch]
        if ctl.continuing:
            state = ctl.starts[ch]
        else:
            at = mode.copy()
            if ctl.chains > 1:
                at = rng.multivariate_normal(mode, cov, method="svd")
            state = hmc_state(at, cov)
        out, end, acc = hmc_chain(
            rng, mdl.density, state, ctl.burnin, ctl.n_iter - ctl.burnin
        )
        pieces.append(natural(out[ctl.burnin :: ctl.thin]))
        accept.append(acc)
        ctl.end(
            ch,
            end,
            start=natural(state["u"]),
            burn=natural(out[: ctl.burnin]),
            accept=acc,
        )
    info: Dict[str, Any] = {
        "n_cases": int(mdl.n),
        "alternatives": [str(v) for v in c.levels],
        "base": str(c.state["base"]),
        "mle": pd.DataFrame({"estimate": est, "std_error": se}, index=names),
        "mle_log_likelihood": loglik,
    }
    res: BayesChoiceResult = assemble(
        _NonhomotheticResult,
        ctl,
        pieces,
        names,
        level=level,
        burnin=burnin,
        info=info,
        stacklevel=4,
        model="nhlogit",
        formula=f"{y} ~ {price} | " + " + ".join(ex),
        n_obs=int(mdl.n),
        sampler="Hamiltonian Monte Carlo",
        acceptance_rate=float(np.mean(accept)),
        prior={
            "alpha, gamma": f"N({prior_mean:g}, {prior_var:g})",
            "kappa": f"N{tuple(kappa_prior)}",
            "ln tau": f"N{tuple(log_tau_prior)}",
        },
        _model=mdl,
        _choice=c,
        _nh={"model": mdl, "expenditure": ex},
    )
    object.__setattr__(res, "_citation_keys", ("rossi2005bayesian",))
    return res


__all__ = ["NonhomotheticModel", "attainable_utility", "bayes_nhlogit"]
