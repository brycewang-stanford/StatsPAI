"""Bayesian Markov-switching regression: ``sp.bayes_mswitch``."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import MethodIncompatibility
from ..mcmc._assemble import assemble
from ..mcmc._chains import ChainRun
from ..mcmc._core import check_mcmc_args, rmvnorm_prec, spawn_rngs
from ..mcmc._sv_regression import _sv_design
from ..mcmc._ts_common import (
    BayesTimeSeriesResult,
    band,
    check_level,
    choice,
    read_series,
)
from ..output._lineage import records_provenance

FN = "sp.bayes_mswitch"


def ergodic(P: np.ndarray) -> np.ndarray:
    """Stationary distribution of the transition matrix ``P``."""
    M = P.shape[0]
    A = np.vstack([P.T - np.eye(M), np.ones(M)])
    b = np.zeros(M + 1)
    b[-1] = 1.0
    out: np.ndarray = np.clip(_lstsq(A, b, rcond=None)[0], 1e-300, None)
    return np.asarray(out / out.sum())


def draw_transitions(
    rng: np.random.Generator,
    P: np.ndarray,
    counts: np.ndarray,
    first: int,
    prior: np.ndarray,
    initial: str,
) -> np.ndarray:
    """``P`` given the path, rows Dirichlet a priori.

    With the ergodic distribution at the first date the rows drawn from
    their Dirichlet conditionals are a proposal, accepted with the ratio of
    the two probabilities of the first state.
    """
    g = rng.gamma(prior + counts)
    new = np.clip(g, 1e-300, None)
    new = new / new.sum(axis=1, keepdims=True)
    if initial == "ergodic":
        ratio = ergodic(new)[first] / ergodic(P)[first]
        if rng.random() >= ratio:
            return P
    return np.asarray(new)


class SwitchingSampler:
    """One Gibbs sweep of ``y_t = x_t'b_{s_t} + w_t'g + sigma_{s_t} e_t``."""

    def __init__(
        self,
        y: np.ndarray,
        X: np.ndarray,
        W: np.ndarray,
        M: int,
        *,
        switch_variance: bool,
        initial: str,
        mean: np.ndarray,
        var: np.ndarray,
        shape: np.ndarray,
        scale: np.ndarray,
        dirichlet: np.ndarray,
    ) -> None:
        self.y, self.X, self.W, self.M = y, X, W, M
        self.sv, self.initial = switch_variance, initial
        self.mean, self.var = mean, var  # M * kx switching, then kw common
        self.shape, self.scale, self.dirichlet = shape, scale, dirichlet
        self.kx, self.kw = X.shape[1], W.shape[1]

    def split(self, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Switching coefficients, one column per regime, and common ones."""
        cut = self.M * self.kx
        return b[:cut].reshape((self.kx, self.M), order="F"), b[cut:]

    def log_density(self, b: np.ndarray, s2: np.ndarray) -> np.ndarray:
        B, g = self.split(b)
        e = (self.y - self.W @ g)[:, None] - self.X @ B
        out: np.ndarray = -0.5 * (np.log(2 * np.pi * s2) + e * e / s2)
        return np.ascontiguousarray(out)

    def first_state(self, P: np.ndarray) -> np.ndarray:
        if self.initial == "ergodic":
            return ergodic(P)
        return np.full(self.M, 1.0 / self.M)

    def sweep(
        self,
        rng: np.random.Generator,
        b: np.ndarray,
        s2: np.ndarray,
        P: np.ndarray,
        kern: Dict[str, Any],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Returns the states, the coefficients, the variances, ``P`` and the
        filtered probabilities."""
        M = self.M
        filt, _ = kern["ms_filter"](
            self.log_density(b, s2), np.ascontiguousarray(P), self.first_state(P)
        )
        s, counts = kern["ms_backward"](rng, filt, np.ascontiguousarray(P))
        P = draw_transitions(rng, P, counts, int(s[0]), self.dirichlet, self.initial)
        D = np.zeros((self.y.size, M * self.kx + self.kw))
        for j in range(M):
            at = s == j
            D[at, j * self.kx : (j + 1) * self.kx] = self.X[at]
        D[:, M * self.kx :] = self.W
        w = 1.0 / s2[s]
        prec = (D * w[:, None]).T @ D + np.diag(1.0 / self.var)
        b, _ = rmvnorm_prec(rng, D.T @ (w * self.y) + self.mean / self.var, prec)
        e2 = (self.y - D @ b) ** 2
        if self.sv:
            n = np.bincount(s, minlength=M)
            ss = np.bincount(s, weights=e2, minlength=M)
            s2 = (self.scale + 0.5 * ss) / rng.gamma(self.shape + 0.5 * n)
        else:
            v = (self.scale[0] + 0.5 * e2.sum()) / rng.gamma(
                self.shape[0] + 0.5 * e2.size
            )
            s2 = np.full(M, v)
        return s, b, s2, P, filt


def _per_regime(value: Any, M: int, name: str, what: str) -> Tuple[np.ndarray, bool]:
    """``(M, 2)`` hyperparameters and whether they are the same in every
    regime."""
    arr = np.asarray(value, dtype=float)
    if arr.shape == (2,):
        arr = np.tile(arr, (M, 1))
    if arr.shape != (M, 2) or not np.isfinite(arr).all() or (arr[:, 1] <= 0).any():
        raise MethodIncompatibility(
            f"{FN}: {name} must be {what}, or one such pair per regime; got "
            f"{value!r}.",
            recovery_hint=f"For instance {name}=(1.0, 1.0).",
        )
    return arr, bool(np.ptp(arr, axis=0).max() == 0.0)


@records_provenance(FN, record_defaults=("seed",))
def bayes_mswitch(
    y: Union[str, np.ndarray, pd.Series],
    data: Optional[pd.DataFrame] = None,
    *,
    regimes: int = 2,
    ar_order: int = 0,
    covariates: Optional[Union[str, Sequence[str], np.ndarray, pd.DataFrame]] = None,
    switch_ar: bool = False,
    switch_variance: bool = False,
    intercept_prior: Any = None,
    coef_prior: Tuple[float, float] = (0.0, 100.0),
    sigma2_prior: Any = None,
    transition_prior: Any = None,
    initial: str = "ergodic",
    order_by: Optional[str] = "intercept",
    draws: int = 10000,
    burnin: int = 2000,
    thin: int = 1,
    chains: int = 1,
    seed: Optional[int] = None,
    level: float = 0.95,
    continue_from: Any = None,
    verbose: bool = False,
    keep_burnin: bool = False,
) -> BayesTimeSeriesResult:
    """Bayesian Markov-switching regression or autoregression.

    ``y_t = c_{s_t} + phi' (y_{t-1}, ..., y_{t-p}) + x_t'b + sigma_{s_t} e_t``
    with ``s_t`` a first-order Markov chain, the dynamic-regression form of
    Stata's ``mswitch dr`` and :func:`statspai.mswitch`. Gibbs sampler: the
    states as one block (forward filter, backward draw), the transition
    probabilities, the coefficients and the variances.

    Parameters
    ----------
    y : str or 1-d array
        The series in time order, or its column in ``data``.
    data : DataFrame, optional
        Needed when ``y`` or ``covariates`` are column names.
    regimes : int, default 2
        Number of states.
    ar_order : int, default 0
        Lags of the series among the regressors.
    covariates : str, list of str, array or DataFrame, optional
        Regressors with the same coefficient in every regime.
    switch_ar, switch_variance : bool, default False
        Let the lag coefficients, the error variance change with the state.
        The intercept always does.
    intercept_prior : (mean, variance), or one pair per regime, optional
        Normal prior of the intercepts. Default: the sample mean and ten
        times the sample variance.
    coef_prior : (mean, variance), default (0, 100)
        Normal prior of each other coefficient.
    sigma2_prior : (shape, scale), or one pair per regime, optional
        Inverse gamma prior of the variances. Default shape 2.5, with the
        prior mean at half the sample variance.
    transition_prior : array, optional
        ``regimes x regimes`` Dirichlet parameters, one row per origin.
        Default 5 on the diagonal and ``1 / (regimes - 1)`` off it: a prior
        mean of 5/6 for staying.
    initial : {'ergodic', 'uniform'}, default 'ergodic'
        Distribution of the first state: the stationary distribution of the
        chain, or equal probabilities.
    order_by : {'intercept', 'sigma', None}, default 'intercept'
        Labels of the regimes. The likelihood does not change when the
        states are renamed, so with equal priors each draw is relabelled so
        that this parameter rises with the number of the regime. ``None``
        keeps the labels of the sampler; use it when the priors differ by
        regime.
    draws, burnin, thin, chains, seed, level
        As in :func:`statspai.bayes_regress`.
    continue_from, verbose, keep_burnin
        As in :func:`statspai.bayes_regress`.

    Returns
    -------
    BayesTimeSeriesResult
        ``params`` has ``Intercept[j]``, ``L1`` (or ``L1[j]``), the
        covariates, ``sigma`` (or ``sigma[j]``) and ``p[i,j]``, the
        probability of moving from state ``i`` to ``j``. ``states`` has the
        posterior probability of each regime by date and
        ``model_info["duration"]`` the expected durations.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> s = np.repeat([0, 1, 0, 1], 50)
    >>> y = np.where(s == 0, -1.0, 1.0) + 0.6 * rng.normal(size=200)
    >>> fit = sp.bayes_mswitch(y, draws=500, burnin=200, seed=1)
    >>> bool(fit.params["Intercept[1]"] < 0 < fit.params["Intercept[2]"])
    True
    >>> bool(fit.states["regime2"].iloc[60:90].min() > 0.5)
    True

    References
    ----------
    [@chib1996calculating], [@albert1993bayesian]
    """
    check_mcmc_args(draws, burnin, thin, chains)
    check_level(level, FN)
    initial = choice(initial, ("ergodic", "uniform"), "initial", FN)
    if order_by is not None:
        order_by = choice(order_by, ("intercept", "sigma"), "order_by", FN)
    if not isinstance(regimes, (int, np.integer)) or regimes < 2:
        raise MethodIncompatibility(
            f"{FN}: regimes must be an integer of at least 2; got {regimes!r}.",
            recovery_hint="For one regime use sp.bayes_regress or sp.bayes_arima.",
        )
    if not isinstance(ar_order, (int, np.integer)) or ar_order < 0:
        raise MethodIncompatibility(
            f"{FN}: ar_order must be a non-negative integer; got {ar_order!r}.",
            recovery_hint="ar_order=1 adds the first lag.",
        )
    if switch_ar and ar_order == 0:
        raise MethodIncompatibility(
            f"{FN}: switch_ar=True needs ar_order >= 1.",
            recovery_hint="Set ar_order, or drop switch_ar.",
        )
    if order_by == "sigma" and not switch_variance:
        raise MethodIncompatibility(
            f"{FN}: order_by='sigma' needs switch_variance=True.",
            recovery_hint="Use order_by='intercept'.",
        )
    M, p = int(regimes), int(ar_order)
    ctl = ChainRun(
        "bayes_mswitch",
        continue_from=continue_from,
        verbose=verbose,
        keep_burnin=keep_burnin,
    )
    vals, index, name = read_series(y, data, FN, p + 5 * M)
    ex, exnames = _sv_design(covariates, data, vals.size, False, index)
    yt = vals[p:]
    n = yt.size
    lagm = np.column_stack(
        [np.empty((n, 0))] + [vals[p - j : vals.size - j] for j in range(1, p + 1)]
    )
    one = np.ones((n, 1))
    com = np.empty((n, 0)) if ex is None else np.asarray(ex)[p:]
    X = np.column_stack([one, lagm]) if switch_ar else one
    W = com if switch_ar else np.column_stack([lagm, com])
    full = np.column_stack([one, lagm, com])
    if _matrix_rank(full) < full.shape[1]:
        raise MethodIncompatibility(
            f"{FN}: the regressors are collinear (with the intercept).",
            recovery_hint="Drop the constant or the repeated column.",
        )
    lagn = [f"L{j}" for j in range(1, p + 1)]
    xn = ["Intercept", *(lagn if switch_ar else [])]
    wn = [*([] if switch_ar else lagn), *(exnames or [])]
    s2y = float(np.var(yt, ddof=1))
    ip, same_i = _per_regime(
        (float(yt.mean()), 10.0 * s2y) if intercept_prior is None else intercept_prior,
        M,
        "intercept_prior",
        "(mean, variance)",
    )
    vp, same_v = _per_regime(
        (2.5, 0.75 * s2y) if sigma2_prior is None else sigma2_prior,
        M,
        "sigma2_prior",
        "(shape, scale)",
    )
    if (vp[:, 0] <= 0).any() or (not same_v and not switch_variance):
        raise MethodIncompatibility(
            f"{FN}: sigma2_prior needs positive shapes, and one pair only when "
            "the variance does not switch.",
            recovery_hint="For instance sigma2_prior=(2.5, 1.0).",
        )
    cp, _ = _per_regime(coef_prior, 1, "coef_prior", "(mean, variance)")
    if transition_prior is None:
        tp: np.ndarray = np.full((M, M), 1.0 / (M - 1))
        np.fill_diagonal(tp, 5.0)
    else:
        tp = np.array(transition_prior, dtype=float)
    if tp.shape != (M, M) or not np.isfinite(tp).all() or (tp <= 0).any():
        raise MethodIncompatibility(
            f"{FN}: transition_prior must be a {M} x {M} array of positive "
            "Dirichlet parameters.",
            recovery_hint="One row per origin, e.g. [[5, 1], [1, 5]].",
        )
    off = tp[~np.eye(M, dtype=bool)]
    same_p = np.ptp(np.diag(tp)) == 0 and np.ptp(off) == 0
    if order_by is not None and not (same_i and same_v and same_p):
        raise MethodIncompatibility(
            f"{FN}: the priors differ by regime, so they name the regimes and "
            "the draws cannot be relabelled.",
            recovery_hint="Pass order_by=None, or the same prior for every regime.",
        )
    kx, kw = X.shape[1], W.shape[1]
    mean = np.full(M * kx + kw, cp[0, 0])
    var = np.full(M * kx + kw, cp[0, 1])
    mean[: M * kx : kx], var[: M * kx : kx] = ip[:, 0], ip[:, 1]
    smp = SwitchingSampler(
        yt,
        X,
        W,
        M,
        switch_variance=switch_variance,
        initial=initial,
        mean=mean,
        var=var,
        shape=vp[:, 0],
        scale=vp[:, 1],
        dirichlet=tp,
    )
    names = [f"{v}[{j + 1}]" for j in range(M) for v in xn] + wn
    names += [f"sigma[{j + 1}]" for j in range(M)] if switch_variance else ["sigma"]
    names += [f"p[{i + 1},{j + 1}]" for i in range(M) for j in range(M)]
    ctl.setup(
        {
            "y": yt,
            "X": X,
            "W": W,
            "spec": [M, p, switch_ar, switch_variance, initial, str(order_by)],
            "prior": [mean, var, vp, tp],
        },
        chains=chains,
        thin=thin,
        burnin=burnin,
        draws=draws,
        seed=seed,
        default_burnin=2000,
        make_rngs=lambda c: spawn_rngs(seed, c),
        exact=True,
    )
    from ._bayes_kernels import kernels

    kern = kernels()
    pieces: List[np.ndarray] = []
    prob = np.zeros((n, M))
    for c in range(ctl.chains):
        ctl.begin(c)
        rng = ctl.rngs[c]
        if ctl.starts[c] is not None:
            b, s2, P = (np.array(v, dtype=float) for v in ctl.starts[c])
        else:
            b, s2, P = _start(rng, smp, tp, s2y, jitter=ctl.chains > 1)
        out = np.empty((draws, len(names)))
        burn = np.empty((ctl.burnin if ctl.keep_burnin else 0, len(names)))
        kept = 0
        for it in range(ctl.n_iter):
            s, b, s2, P, _ = smp.sweep(rng, b, s2, P, kern)
            keep = it >= ctl.burnin and (it - ctl.burnin) % ctl.thin == 0
            if not keep and it >= len(burn):
                continue
            B, g = smp.split(b)
            lab: np.ndarray = np.arange(M)
            if order_by is not None:
                lab = np.argsort(B[0] if order_by == "intercept" else s2)
            v = s2[lab] if switch_variance else s2[:1]
            row = np.concatenate(
                [
                    B[:, lab].ravel(order="F"),
                    g,
                    np.sqrt(v),
                    P[np.ix_(lab, lab)].ravel(),
                ]
            )
            if keep:
                out[kept] = row
                kept += 1
                prob[np.arange(n), np.argsort(lab)[s]] += 1.0
            else:
                burn[it] = row
        pieces.append(out)
        ctl.end(c, (b, s2, P), burn=burn)
    total = float(draws * ctl.chains)
    prev = ctl.prev
    if prev is not None:
        prob = prob + prev._extras["state_counts"]
        total += prev._extras["state_total"]
    info: Dict[str, Any] = {
        "regimes": M,
        "ar_order": p,
        "initial": initial,
        "order_by": order_by,
        "n_effective": n,
        "series": name,
    }
    res: BayesTimeSeriesResult = assemble(
        BayesTimeSeriesResult,
        ctl,
        pieces,
        names,
        level=level,
        burnin=burnin,
        info=info,
        stacklevel=4,
        model="mswitch",
        formula=f"{name} ~ {M} regimes, AR({p})"
        + (", switching variance" if switch_variance else ""),
        n_obs=n,
        sampler="Gibbs, states drawn as one block",
        acceptance_rate=None,
        prior={
            "Intercept": _say("N", ip, same_i),
            "coefficients": f"N({cp[0, 0]:g}, {cp[0, 1]:g}) each",
            "sigma^2": _say("IG", vp, same_v),
            "transitions": "Dirichlet rows " + str(np.round(tp, 4).tolist()),
        },
        _model=None,
        _extras={"state_counts": prob, "state_total": total},
    )
    res.states = pd.DataFrame(
        prob / total, index=index[p:], columns=[f"regime{j + 1}" for j in range(M)]
    )
    stay = res.draws[[f"p[{j + 1},{j + 1}]" for j in range(M)]].to_numpy()
    dur = band(1.0 / np.clip(1.0 - stay, 1e-12, None), level, res.states.columns)
    dur.insert(0, "median", np.median(1.0 / np.clip(1.0 - stay, 1e-12, None), axis=0))
    info["duration"] = dur
    return res


def _say(dist: str, pairs: np.ndarray, same: bool) -> str:
    if same:
        return f"{dist}({pairs[0, 0]:g}, {pairs[0, 1]:g}) each"
    return "; ".join(f"{dist}({a:g}, {b:g})" for a, b in pairs)


def _start(
    rng: np.random.Generator,
    smp: SwitchingSampler,
    tp: np.ndarray,
    s2y: float,
    jitter: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Intercepts at the quantiles of the series, other coefficients zero."""
    M = smp.M
    q = np.quantile(smp.y, (np.arange(M) + 0.5) / M)
    if jitter:
        q = q + 0.25 * np.sqrt(s2y) * rng.standard_normal(M)
    b = np.zeros(M * smp.kx + smp.kw)
    b[: M * smp.kx : smp.kx] = q
    return b, np.full(M, 0.5 * s2y), tp / tp.sum(axis=1, keepdims=True)


__all__ = ["bayes_mswitch"]
