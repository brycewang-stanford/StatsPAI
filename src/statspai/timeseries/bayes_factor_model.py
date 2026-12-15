"""Bayesian dynamic factor model: ``sp.bayes_dfm``."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import linalg

from .._input_validation import check_columns
from ..exceptions import DataInsufficient, MethodIncompatibility
from ..mcmc._assemble import assemble
from ..mcmc._chains import ChainRun
from ..mcmc._core import check_mcmc_args, rmvnorm_prec, spawn_rngs
from ..mcmc._ts_common import BayesTimeSeriesResult, band, check_level, choice
from ..output._lineage import records_provenance

FN = "sp.bayes_dfm"


class FactorSampler:
    """One Gibbs sweep of ``Y_t = Lam f_t + e_t``, ``f_t = Phi_1 f_{t-1} + ...
    + v_t`` with diagonal error covariances; missing ``Y`` are skipped.

    ``initial_var`` is the variance of the first ``p`` factors; ``None``
    starts the autoregression from zeros before the sample.
    """

    def __init__(
        self,
        Y: np.ndarray,
        k: int,
        p: int,
        *,
        loading_prior: Tuple[float, float],
        coef_prior: Tuple[float, float],
        idio_prior: Tuple[float, float],
        factor_prior: Tuple[float, float],
        initial_var: Optional[float],
    ) -> None:
        self.Y, self.k, self.p = Y, k, p
        self.T, self.n = Y.shape
        self.seen = ~np.isnan(Y)
        self.Y0 = np.where(self.seen, Y, 0.0)
        self.full = bool(self.seen.all())
        self.lp, self.cp, self.ip, self.fp = (
            loading_prior,
            coef_prior,
            idio_prior,
            factor_prior,
        )
        self.initial_var = initial_var

    def factors(
        self,
        rng: np.random.Generator,
        Lam: np.ndarray,
        Phi: np.ndarray,
        s2: np.ndarray,
        q2: np.ndarray,
    ) -> np.ndarray:
        """The path of the factors as one block, from its banded precision."""
        T, k, p = self.T, self.k, self.p
        W = self.seen / s2
        blocks = np.zeros((p + 1, T, k, k))  # [l, t] = P[t + l, t]
        if self.full:
            blocks[0] += (Lam.T / s2) @ Lam
        else:
            blocks[0] += np.einsum("ij,ti,il->tjl", Lam, W, Lam)
        C = [np.eye(k), *(-Phi[j] for j in range(p))]
        first = 0
        if self.initial_var is not None:
            first = p
            blocks[0][:p] += np.eye(k) / self.initial_var
        for a in range(p + 1):
            for b in range(a, p + 1):
                # residual of date t loads on f_{t-a} with C_a, f_{t-b} with C_b
                t = np.arange(max(first, b), T)
                blocks[b - a][t - b] += (C[a].T / q2) @ C[b]
        bw = (p + 1) * k - 1
        ab = np.zeros((bw + 1, T * k))
        for lag in range(p + 1):
            for i in range(k):
                for j in range(k):
                    off = lag * k + i - j
                    if off >= 0:
                        ab[off, j : (T - lag) * k : k] = blocks[lag, : T - lag, i, j]
        rhs = ((self.Y0 * W) @ Lam).ravel()
        L = linalg.cholesky_banded(ab, lower=True, check_finite=False)
        mean = linalg.cho_solve_banded((L, True), rhs, check_finite=False)
        up = np.zeros_like(L)
        for r in range(bw + 1):
            up[bw - r, r:] = L[r, : T * k - r]
        e = linalg.solve_banded(
            (0, bw), up, rng.standard_normal(T * k), check_finite=False
        )
        return np.asarray((mean + e).reshape(T, k))

    def sweep(
        self,
        rng: np.random.Generator,
        Lam: np.ndarray,
        Phi: np.ndarray,
        s2: np.ndarray,
        q2: np.ndarray,
    ) -> Tuple[np.ndarray, ...]:
        """Returns ``f, Lam, Phi, s2, q2``."""
        k, p = self.k, self.p
        f = self.factors(rng, Lam, Phi, s2, q2)
        Lam, s2 = Lam.copy(), s2.copy()
        for i in range(self.n):
            at = self.seen[:, i]
            y, F = self.Y0[at, i], f[at]
            m = min(i, k)
            if i < k:
                y = y - F[:, i]
            if m:
                G = F[:, :m]
                prec = G.T @ G / s2[i] + np.eye(m) / self.lp[1]
                Lam[i, :m], _ = rmvnorm_prec(
                    rng, G.T @ y / s2[i] + self.lp[0] / self.lp[1], prec
                )
                y = y - G @ Lam[i, :m]
            s2[i] = (self.ip[1] + 0.5 * float(y @ y)) / rng.gamma(
                self.ip[0] + 0.5 * y.size
            )
        padded = np.vstack([np.zeros((p, k)), f])
        first = 0 if self.initial_var is None else p
        X = np.column_stack(
            [padded[p + first - j : padded.shape[0] - j] for j in range(1, p + 1)]
        )
        Phi, q2 = Phi.copy(), q2.copy()
        XX = X.T @ X
        for j in range(k):
            t = f[first:, j]
            prec = XX / q2[j] + np.eye(k * p) / self.cp[1]
            coef, _ = rmvnorm_prec(rng, X.T @ t / q2[j] + self.cp[0] / self.cp[1], prec)
            Phi[:, j, :] = coef.reshape(p, k)
            e = t - X @ coef
            q2[j] = (self.fp[1] + 0.5 * float(e @ e)) / rng.gamma(
                self.fp[0] + 0.5 * e.size
            )
        return f, Lam, Phi, s2, q2


def _pair(value: Any, name: str, gamma: bool) -> Tuple[float, float]:
    try:
        a, b = (float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"{FN}: {name} must be two numbers; got {value!r}.",
            recovery_hint=f"For instance {name}=(2.5, 0.75).",
        ) from exc
    if not (np.isfinite([a, b]).all() and b > 0 and (a > 0 or not gamma)):
        raise MethodIncompatibility(
            f"{FN}: {name}={value!r} is not valid.",
            recovery_hint=(
                "Shape and scale must be positive."
                if gamma
                else "Give (mean, variance) with variance > 0."
            ),
        )
    return a, b


def _matrix(
    data: Any, variables: Optional[Sequence[str]]
) -> Tuple[np.ndarray, List[str], Any]:
    from ._forecast_common import require_time_order

    if not isinstance(data, pd.DataFrame):
        arr = np.asarray(data, dtype=float)
        if arr.ndim != 2:
            raise MethodIncompatibility(
                f"{FN}: data must be a DataFrame or a 2-d array, dates in rows.",
                recovery_hint="Pass one column per series.",
            )
        data = pd.DataFrame(arr, columns=[f"y{j + 1}" for j in range(arr.shape[1])])
    if variables is None:
        variables = data.select_dtypes(include=[np.number]).columns.tolist()
    names = [str(v) for v in variables]
    check_columns(data, {"variables": list(variables)}, function=FN)
    if len(set(names)) < len(names):
        raise MethodIncompatibility(
            f"{FN}: the same series is listed twice.",
            recovery_hint="Each series may enter once.",
        )
    require_time_order(data.index, fn=FN)
    Y = data[list(variables)].to_numpy(dtype=float)
    if np.isinf(Y).any():
        raise MethodIncompatibility(
            f"{FN}: the data have infinite values.",
            recovery_hint="Missing values may be NaN; infinite values are errors.",
        )
    return Y, names, data.index


@records_provenance(FN, record_defaults=("seed",))
def bayes_dfm(
    data: pd.DataFrame,
    variables: Optional[Sequence[str]] = None,
    *,
    factors: int = 1,
    factor_lags: int = 1,
    standardize: bool = True,
    loading_prior: Tuple[float, float] = (0.0, 10.0),
    coef_prior: Tuple[float, float] = (0.0, 1.0),
    idiosyncratic_prior: Tuple[float, float] = (2.5, 0.75),
    factor_var_prior: Tuple[float, float] = (2.5, 0.75),
    initial: str = "diffuse",
    horizon: int = 0,
    draws: int = 5000,
    burnin: int = 2000,
    thin: int = 1,
    chains: int = 1,
    seed: Optional[int] = None,
    level: float = 0.95,
    continue_from: Any = None,
    verbose: bool = False,
    keep_burnin: bool = False,
) -> BayesTimeSeriesResult:
    """Bayesian dynamic factor model with a vector autoregression in factors.

    ``Y_t = Lambda f_t + e_t`` and ``f_t = Phi_1 f_{t-1} + ... + Phi_p
    f_{t-p} + v_t``, the errors independent across series and factors. The
    first ``factors`` rows of ``Lambda`` are unit lower triangular: factor
    ``j`` has loading one on series ``j`` and zero on the series before it,
    so **the order of the first series is part of the model**. The factors
    are drawn as one block from their banded precision matrix.

    Parameters
    ----------
    data : DataFrame
        The series in time order, one column each. Missing values are
        allowed anywhere: they carry no information and need no filling.
    variables : sequence of str, optional
        Columns to use, in the order that identifies the factors. Default
        every numeric column.
    factors : int, default 1
        Number of factors.
    factor_lags : int, default 1
        Lags of the factor autoregression.
    standardize : bool, default True
        Centre and scale every series first. The loadings and variances then
        refer to standardised series; the forecasts are on the original
        scale. With ``False`` the series are used as they are (the model has
        no intercept).
    loading_prior : (mean, variance), default (0, 10)
        Normal prior of each free loading.
    coef_prior : (mean, variance), default (0, 1)
        Normal prior of each element of ``Phi``.
    idiosyncratic_prior, factor_var_prior : (shape, scale)
        Inverse gamma priors of the error variances of the series and of the
        factors, default (2.5, 0.75) with mean 0.5.
    initial : {'diffuse', 'zero'}, default 'diffuse'
        ``'diffuse'``: the first ``factor_lags`` factors are ``N(0, 10)``.
        ``'zero'``: the factors before the sample are zero.
    horizon : int, default 0
        Forecast this many periods (``.forecasts``, indexed by step and
        series).
    draws, burnin, thin, chains, seed, level
        As in :func:`statspai.bayes_regress`.
    continue_from, verbose, keep_burnin
        As in :func:`statspai.bayes_regress`.

    Returns
    -------
    BayesTimeSeriesResult
        ``params`` has ``loading[y,f1]``, ``phi[f1,L1.f1]``, ``sigma[y]`` and
        ``sigma_factor[f1]``; ``states`` the factors by date with their
        bands; ``model_info["common_share"]`` the share of the variance of
        each series due to the factors, at the posterior mean.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> f = np.zeros(150)
    >>> for t in range(1, 150):
    ...     f[t] = 0.8 * f[t - 1] + rng.normal()
    >>> df = pd.DataFrame({f"y{j}": f * (1 - 0.2 * j) + rng.normal(size=150)
    ...                    for j in range(4)})
    >>> fit = sp.bayes_dfm(df, factors=1, draws=300, burnin=200, seed=1)
    >>> bool(np.corrcoef(fit.states["f1"], f)[0, 1] > 0.9)
    True

    References
    ----------
    [@chan2009efficient]
    """
    check_mcmc_args(draws, burnin, thin, chains)
    check_level(level, FN)
    initial = choice(initial, ("diffuse", "zero"), "initial", FN)
    for nm, val, low in (
        ("factors", factors, 1),
        ("factor_lags", factor_lags, 1),
        ("horizon", horizon, 0),
    ):
        if isinstance(val, bool) or int(val) != val or val < low:
            raise MethodIncompatibility(
                f"{FN}: {nm} must be an integer of at least {low}; got {val!r}.",
                recovery_hint="factors=1, factor_lags=1 is the smallest model.",
            )
    k, p, horizon = int(factors), int(factor_lags), int(horizon)
    Y, names, index = _matrix(data, variables)
    T, n = Y.shape
    if n < 2 * k + 1:
        raise MethodIncompatibility(
            f"{FN}: {k} factor(s) need at least {2 * k + 1} series; got {n}.",
            recovery_hint="Use fewer factors or add series.",
        )
    count = (~np.isnan(Y)).sum(axis=0)
    if T < 10 + p * k or count.min() < 5:
        raise DataInsufficient(
            f"{FN}: {T} dates, and the series with the fewest values has "
            f"{int(count.min())}; need at least {10 + p * k} and 5.",
            recovery_hint="Drop the short series or use a longer sample.",
        )
    centre, scale = np.zeros(n), np.ones(n)
    sd = np.nanstd(Y, axis=0, ddof=1)
    flat = [
        v
        for v, s, m in zip(names, sd, np.nanmax(np.abs(Y), axis=0))
        if s <= 1e-12 * m or s == 0
    ]
    if flat:
        raise MethodIncompatibility(
            f"{FN}: {flat} are constant.", recovery_hint="Drop them."
        )
    if standardize:
        centre, scale = np.nanmean(Y, axis=0), sd
    pri = {
        "loading_prior": _pair(loading_prior, "loading_prior", False),
        "coef_prior": _pair(coef_prior, "coef_prior", False),
        "idio_prior": _pair(idiosyncratic_prior, "idiosyncratic_prior", True),
        "factor_prior": _pair(factor_var_prior, "factor_var_prior", True),
    }
    ctl = ChainRun(
        "bayes_dfm",
        continue_from=continue_from,
        verbose=verbose,
        keep_burnin=keep_burnin,
    )
    U = (Y - centre) / scale
    smp = FactorSampler(
        U, k, p, initial_var=10.0 if initial == "diffuse" else None, **pri
    )
    free = [(i, j) for j in range(k) for i in range(n) if i > j]
    fi, fj = np.array([a for a, _ in free]), np.array([b for _, b in free])
    fs = [f"f{j + 1}" for j in range(k)]
    labels = (
        [f"loading[{names[i]},{fs[j]}]" for i, j in free]
        + [f"phi[{a},L{q + 1}.{b}]" for a in fs for q in range(p) for b in fs]
        + [f"sigma[{v}]" for v in names]
        + [f"sigma_factor[{a}]" for a in fs]
    )
    ctl.setup(
        {"Y": np.nan_to_num(U, nan=1e99), "spec": [k, p, initial], "prior": pri},
        chains=chains,
        thin=thin,
        burnin=burnin,
        draws=draws,
        seed=seed,
        default_burnin=2000,
        make_rngs=lambda c: spawn_rngs(seed, c),
        exact=True,
    )
    every = max(1, draws * ctl.chains // 4000)
    pieces, paths, ahead = [], [], []
    for c in range(ctl.chains):
        ctl.begin(c)
        rng = ctl.rngs[c]
        if ctl.starts[c] is not None:
            state = tuple(np.array(v, dtype=float) for v in ctl.starts[c])
        else:
            state = _start(rng, n, k, p, jitter=ctl.chains > 1)
        out = np.empty((draws, len(labels)))
        burn = np.empty((ctl.burnin if ctl.keep_burnin else 0, len(labels)))
        kept = 0
        for it in range(ctl.n_iter):
            f, *state = smp.sweep(rng, *state)  # type: ignore[assignment]
            keep = it >= ctl.burnin and (it - ctl.burnin) % ctl.thin == 0
            if not keep and it >= len(burn):
                continue
            Lam, Phi, s2, q2 = state
            row = np.concatenate(
                [
                    Lam[fi, fj],
                    Phi.transpose(1, 0, 2).ravel(),
                    np.sqrt(s2),
                    np.sqrt(q2),
                ]
            )
            if not keep:
                burn[it] = row
                continue
            out[kept] = row
            if kept % every == 0:
                paths.append(f)
                if horizon:
                    ahead.append(_simulate(rng, f, state, horizon) * scale + centre)
            kept += 1
        pieces.append(out)
        ctl.end(c, tuple(state), burn=burn)
    info: Dict[str, Any] = {
        "factors": k,
        "factor_lags": p,
        "standardized": bool(standardize),
        "initial": initial,
        "n_missing": int(T * n - count.sum()),
    }
    res: BayesTimeSeriesResult = assemble(
        BayesTimeSeriesResult,
        ctl,
        pieces,
        labels,
        level=level,
        burnin=burnin,
        info=info,
        stacklevel=4,
        model="dfm",
        formula=f"{n} series ~ {k} factor(s), VAR({p})",
        n_obs=T,
        sampler="Gibbs, factors drawn as one block",
        acceptance_rate=None,
        prior={
            "loadings": f"N({pri['loading_prior'][0]:g}, {pri['loading_prior'][1]:g})",
            "Phi": f"N({pri['coef_prior'][0]:g}, {pri['coef_prior'][1]:g})",
            "series variances": "IG({:g}, {:g})".format(*pri["idio_prior"]),
            "factor variances": "IG({:g}, {:g})".format(*pri["factor_prior"]),
        },
        _model=None,
    )
    F = np.stack(paths)
    cols = {}
    for j, nm in enumerate(fs):
        tab = band(F[:, :, j], level, index)
        cols[nm] = tab["mean"]
        cols[f"{nm}_lower"], cols[f"{nm}_upper"] = tab["lower"], tab["upper"]
    res.states = pd.DataFrame(cols, index=index)
    Lm = np.zeros((n, k))
    Lm[np.arange(k), np.arange(k)] = 1.0
    Lm[fi, fj] = res.params.to_numpy()[: len(free)]
    vc = np.var(F.mean(axis=0) @ Lm.T, axis=0, ddof=1)
    ve = res.params[[f"sigma[{v}]" for v in names]].to_numpy() ** 2
    info["common_share"] = pd.Series(vc / (vc + ve), index=names)
    if horizon:
        H = np.stack(ahead)
        lo = (1.0 - level) / 2.0
        q = np.quantile(H, [lo, 1.0 - lo], axis=0)
        at = pd.MultiIndex.from_product(
            [range(1, horizon + 1), names], names=["step", "variable"]
        )
        res.forecasts = pd.DataFrame(
            {
                "mean": H.mean(axis=0).ravel(),
                "sd": H.std(axis=0, ddof=1).ravel(),
                "lower": q[0].ravel(),
                "upper": q[1].ravel(),
            },
            index=at,
        )
    return res


def _start(
    rng: np.random.Generator, n: int, k: int, p: int, jitter: bool
) -> Tuple[np.ndarray, ...]:
    Lam = np.zeros((n, k))
    Lam[np.arange(k), np.arange(k)] = 1.0
    Phi = np.zeros((p, k, k))
    Phi[0] = 0.5 * np.eye(k)
    if jitter:
        Lam[k:] = 0.5 * rng.standard_normal((n - k, k))
        Phi[0] = np.diag(rng.uniform(0.0, 0.9, k))
    return Lam, Phi, np.full(n, 0.5), np.full(k, 0.5)


def _simulate(
    rng: np.random.Generator, f: np.ndarray, state: Any, horizon: int
) -> np.ndarray:
    """Series over the next ``horizon`` dates, one path."""
    Lam, Phi, s2, q2 = state
    p, k = Phi.shape[0], Phi.shape[1]
    path = list(f[-p:])
    out = np.empty((horizon, Lam.shape[0]))
    for h in range(horizon):
        new = sum(Phi[j] @ path[-1 - j] for j in range(p))
        new = new + np.sqrt(q2) * rng.standard_normal(k)
        path.append(np.asarray(new))
        out[h] = Lam @ path[-1] + np.sqrt(s2) * rng.standard_normal(len(s2))
    return out


__all__ = ["bayes_dfm"]
