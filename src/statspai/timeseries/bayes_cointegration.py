"""Bayesian cointegration: ``sp.bayes_vecm``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._input_validation import check_columns
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import DataInsufficient, MethodIncompatibility
from ..mcmc._assemble import assemble
from ..mcmc._chains import ChainRun
from ..mcmc._core import check_mcmc_args, spawn_rngs
from ..mcmc._ts_common import CITATIONS, TITLES, check_level, choice, run_marginal
from ..mcmc.regress import BayesRegressResult
from ..output._lineage import records_provenance
from ._bayes_vecm_core import LinearBeta, cross_products, kls_sweep

FN = "sp.bayes_vecm"
_ALIASES = {
    "c": "c",
    "constant": "c",
    "rc": "rc",
    "rconstant": "rc",
    "n": "n",
    "none": "n",
    "rt": "rt",
    "rtrend": "rt",
    "ct": "ct",
    "trend": "ct",
}


@dataclass(repr=False)
class BayesVECMResult(BayesRegressResult):
    """Posterior of :func:`bayes_vecm`.

    ``params`` and ``draws`` hold the free elements of ``beta``, then
    ``alpha`` and the short-run coefficients, named ``beta[x,_ce1]``,
    ``alpha[D_y,_ce1]`` and ``D_y:LD.x``.

    Attributes
    ----------
    beta : pd.DataFrame
        Cointegrating vectors: posterior medians, normalised as fitted
        (``prior='linear'``) or on the first ``rank`` variables.
    alpha : pd.DataFrame
        Adjustment coefficients, posterior medians.
    pi : pd.DataFrame
        Posterior mean of the long-run matrix ``alpha beta'``, which does not
        depend on a normalisation. ``pi_sd`` has the standard deviations.
    sigma : pd.DataFrame
        Posterior mean of the error covariance.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> w = np.cumsum(rng.normal(size=200))
    >>> df = pd.DataFrame({"y": w + rng.normal(size=200),
    ...                    "x": 0.5 * w + rng.normal(size=200)})
    >>> fit = sp.bayes_vecm(df, ["y", "x"], draws=300, burnin=200, seed=1)
    >>> isinstance(fit, sp.BayesVECMResult)
    True
    >>> fit.pi.shape
    (2, 2)
    """

    beta: Optional[pd.DataFrame] = field(default=None, repr=False)
    alpha: Optional[pd.DataFrame] = field(default=None, repr=False)
    pi: Optional[pd.DataFrame] = field(default=None, repr=False)
    pi_sd: Optional[pd.DataFrame] = field(default=None, repr=False)
    sigma: Optional[pd.DataFrame] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_citation_keys", CITATIONS["vecm"])

    @property
    def method(self) -> str:
        """Name of the model and its sampler, for the payload."""
        return f"{TITLES['vecm']} ({self.sampler})"

    def summary(self) -> str:
        """Text table of the posterior and the long-run matrix."""
        lines = super().summary().split("\n")
        lines[0] = f"{TITLES['vecm']}    {self.formula}"
        if self.pi is not None:
            lines += [
                "",
                "Long-run matrix alpha beta', posterior mean:",
                self.pi.to_string(float_format=lambda v: f"{v:.5g}"),
            ]
        return "\n".join(lines)


def _blocks(
    data: pd.DataFrame,
    names: List[str],
    lags: int,
    case: str,
    exog: Optional[Sequence[str]],
    season: Optional[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[str]]:
    """Differences, lagged levels and short-run regressors, dated as in
    :func:`statspai.vec`."""
    from ._coint_exog import check_full_rank, levels_and_exog

    levels, extra, extra_names, _ = levels_and_exog(data, names, exog, season, FN)
    n, k = levels.shape
    T = n - lags - 1
    if T < 2 * k + k * lags + 5:
        raise DataInsufficient(
            f"{FN}: {n} observations are too few for {lags} lagged difference(s) "
            f"of {k} series.",
            recovery_hint="Use fewer lags or a longer sample.",
        )
    dY = np.diff(levels, axis=0)
    L = levels[lags:-1]
    parts = [dY[lags - j : len(dY) - j] for j in range(1, lags + 1)]
    labels = [
        ("LD." if j == 1 else f"L{j}D.") + v for j in range(1, lags + 1) for v in names
    ]
    if extra_names:
        parts.append(extra[lags + 1 :])
        labels += extra_names
    clock = np.arange(1.0, T + 1.0)
    if case in ("c", "rt", "ct"):
        parts.append(np.ones((T, 1)))
        labels.append("_cons")
    if case == "ct":
        parts.append(clock[:, None])
        labels.append("_trend")
    inside = list(names)
    if case == "rc":
        L, inside = np.column_stack([L, np.ones(T)]), [*names, "_cons"]
    elif case == "rt":
        L, inside = np.column_stack([L, clock - 1.0]), [*names, "_trend"]
    Z = np.column_stack(parts) if parts else np.empty((T, 0))
    check_full_rank(Z, labels, FN)
    return dY[lags:], np.ascontiguousarray(L), Z, inside, labels


def _read_pattern(pattern: Any, rows: List[str], rank: int) -> np.ndarray:
    """The fixed elements of ``beta`` (NaN where free)."""
    k1 = len(rows)
    if pattern is None:
        out: np.ndarray = np.full((k1, rank), np.nan)
        out[:rank] = np.eye(rank)
        return out
    if isinstance(pattern, pd.DataFrame):
        missing = [v for v in rows if v not in pattern.index]
        if missing:
            raise MethodIncompatibility(
                f"{FN}: beta_pattern has no row for {missing}.",
                recovery_hint=f"Give one row for each of {rows}.",
            )
        out = pattern.loc[rows].to_numpy(dtype=float)
    else:
        out = np.array(pattern, dtype=float)
        if out.ndim == 1:
            out = out[:, None]
    if out.shape != (k1, rank):
        raise MethodIncompatibility(
            f"{FN}: beta_pattern must be {k1} x {rank} (rows {rows}); got "
            f"{out.shape}.",
            recovery_hint="Use NaN for a free element and a number for a fixed one.",
        )
    if (np.nan_to_num(out) == 0).all(axis=0).any():
        raise MethodIncompatibility(
            f"{FN}: every column of beta_pattern needs one fixed element that is "
            "not zero; otherwise the scale of the relation is free.",
            recovery_hint="Put 1 (or -1) in the row of the variable the relation "
            "is solved for.",
        )
    if not np.isnan(out).any():
        raise MethodIncompatibility(
            f"{FN}: beta_pattern fixes every element; there is nothing to estimate "
            "in beta.",
            recovery_hint="Regress the differences on the known relation instead.",
        )
    return out


def _limits(
    value: Any, names: List[str], what: str, positive: bool
) -> Dict[str, Tuple[float, float]]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        try:
            pair = (float(value[0]), float(value[1]))
        except (TypeError, ValueError, IndexError) as exc:
            raise MethodIncompatibility(
                f"{FN}: {what} must be a pair or a dict of pairs; got {value!r}.",
                recovery_hint=f"For instance {what}={{{names[0]!r}: (0, 1)}}.",
            ) from exc
        value = {nm: pair for nm in names}
    unknown = [nm for nm in value if nm not in names]
    if unknown:
        raise MethodIncompatibility(
            f"{FN}: {what} names {unknown}, which are not free elements of beta.",
            recovery_hint=f"The free elements are {names}.",
        )
    out = {str(nm): (float(p[0]), float(p[1])) for nm, p in value.items()}
    bad = [nm for nm, (a, b) in out.items() if (b <= 0 if positive else a >= b)]
    if bad:
        raise MethodIncompatibility(
            f"{FN}: {what} for {bad} is not valid.",
            recovery_hint=(
                "Give (mean, variance) with variance > 0."
                if positive
                else "Give (lower, upper) with lower < upper."
            ),
        )
    return out


@records_provenance(FN, record_defaults=("seed",))
def bayes_vecm(
    data: pd.DataFrame,
    variables: Optional[Sequence[str]] = None,
    *,
    lags: int = 1,
    rank: int = 1,
    trend: str = "c",
    prior: str = "space",
    exog: Optional[Sequence[str]] = None,
    season: Optional[int] = None,
    beta_pattern: Any = None,
    beta_prior: Union[None, Tuple[float, float], Dict[str, Tuple[float, float]]] = None,
    beta_bounds: Union[
        None, Tuple[float, float], Dict[str, Tuple[float, float]]
    ] = None,
    space_center: Any = None,
    space_tau: float = 1.0,
    shrink: float = 10.0,
    coef_prior_var: Optional[float] = None,
    sigma_df: Optional[float] = None,
    sigma_scale: Any = None,
    draws: int = 5000,
    burnin: int = 1000,
    thin: int = 1,
    chains: int = 1,
    seed: Optional[int] = None,
    level: float = 0.95,
    continue_from: Any = None,
    verbose: bool = False,
    keep_burnin: bool = False,
) -> BayesVECMResult:
    """Bayesian vector error correction model with reduced rank.

    ``dY_t = alpha beta' Y_{t-1} + sum_j Gamma_j dY_{t-j} + ... + u_t`` with
    ``u_t ~ N(0, Sigma)`` and ``alpha beta'`` of rank ``rank``. The
    deterministic terms and the dating follow :func:`statspai.vec`.

    Parameters
    ----------
    data : DataFrame
        The series in levels, in time order.
    variables : sequence of str, optional
        Series of the system; default every numeric column.
    lags : int, default 1
        Lagged differences, as in :func:`statspai.vec` (Stata's
        ``lags()`` minus one).
    rank : int, default 1
        Number of cointegrating relations, below the number of series.
    trend : {'c', 'rc', 'n', 'rt', 'ct'}, default 'c'
        Deterministic terms, as in :func:`statspai.vec`.
    prior : {'space', 'linear'}, default 'space'
        ``'space'``: prior on the cointegrating space, not on a normalised
        vector. ``beta`` is semi-orthogonal and, by default, every space is
        equally likely; ``alpha`` is normal given ``beta``. The posterior
        does not depend on which variable the relation is solved for.
        ``'linear'``: ``beta`` is identified by fixed elements
        (``beta_pattern``) and the free ones have a flat prior, a normal
        prior (``beta_prior``) or bounds. ``alpha``, the short-run
        coefficients and ``Sigma`` have the usual diffuse prior and are
        integrated out in closed form.
    exog : sequence of str, optional
        Unrestricted exogenous columns, as in :func:`statspai.vec`.
    season : int, optional
        Number of seasons: adds ``season - 1`` centred dummies.
    beta_pattern : DataFrame or array, optional
        For ``prior='linear'``: one row per variable (then ``_cons`` or
        ``_trend`` when it is restricted) and one column per relation, NaN
        for a free element and a number for a fixed one. Default: the
        identity in the first ``rank`` rows.
    beta_prior : (mean, variance) or dict, optional
        Normal prior of the free elements: one pair for all, or ``{name:
        (mean, variance)}`` with names such as ``'beta[x,_ce1]'``.
    beta_bounds : (lower, upper) or dict, optional
        Truncation of the free elements, in the same format.
    space_center : array, optional
        For ``prior='space'``: a ``k x rank`` matrix whose columns span the
        space the prior is centred on.
    space_tau : float, default 1
        How far the space may lie from ``space_center``: 1 is the uniform
        prior, values toward 0 concentrate on the centre.
    shrink : float, default 10
        ``nu`` in ``vec(alpha) | beta, Sigma ~ N(0, nu (beta'P^{-1}beta)^{-1}
        (x) Sigma)``; smaller values shrink the long-run matrix to zero. It
        is on the scale ``1 / variance of the levels``.
    coef_prior_var : float, optional
        Variance of independent ``N(0, v)`` priors of the short-run
        coefficients (``prior='space'``). Default flat.
    sigma_df, sigma_scale : optional
        ``Sigma ~ IW(sigma_df, sigma_scale)`` with ``prior='space'``.
        Default ``K + 2`` degrees of freedom and the residual covariance of
        the least squares fit, so that the prior mean is that matrix.
    draws, burnin, thin, chains, seed, level
        As in :func:`statspai.bayes_regress`.
    continue_from, verbose, keep_burnin
        As in :func:`statspai.bayes_regress`.

    Returns
    -------
    BayesVECMResult
        ``beta``, ``alpha``, ``pi`` (the matrix ``alpha beta'``), ``sigma``,
        and ``params`` / ``draws`` of every coefficient.

    Notes
    -----
    Normalising ``beta`` on a variable gives the free elements Cauchy-like
    tails: under a flat prior, and for the normalised ``beta`` reported with
    ``prior='space'``, the posterior mean need not exist. Read the median
    and the interval in ``table``, or ``pi``. A normal ``beta_prior`` or
    finite ``beta_bounds`` restores the moments.

    ``prior='space'`` is uniform over directions in the units of the data, so
    series on very different scales (a log next to a rate in percent) should
    be rescaled first, and ``shrink`` is read in the same units.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> w = np.cumsum(rng.normal(size=250))
    >>> df = pd.DataFrame({"y": w + rng.normal(size=250),
    ...                    "x": 0.5 * w + rng.normal(size=250)})
    >>> fit = sp.bayes_vecm(df, ["y", "x"], lags=1, rank=1, draws=500,
    ...                     burnin=200, seed=1)
    >>> bool(abs(fit.beta.loc["x", "_ce1"] + 2.0) < 0.5)
    True

    References
    ----------
    [@koop2010efficient], [@bauwens1999bayesian]
    """
    check_mcmc_args(draws, burnin, thin, chains)
    check_level(level, FN)
    prior = choice(prior, ("space", "linear"), "prior", FN)
    case = _ALIASES.get(str(trend).lower())
    if case is None:
        raise MethodIncompatibility(
            f"{FN}: trend={trend!r} is not one of 'c', 'rc', 'n', 'rt', 'ct'.",
            recovery_hint="Use trend='c' for an unrestricted constant.",
        )
    ctl = ChainRun(
        "bayes_vecm",
        continue_from=continue_from,
        verbose=verbose,
        keep_burnin=keep_burnin,
    )
    if variables is None:
        variables = data.select_dtypes(include=[np.number]).columns.tolist()
    names = [str(v) for v in variables]
    check_columns(data, {"variables": list(variables)}, function=FN)
    K = len(names)
    lags, rank = int(lags), int(rank)
    if K < 2 or lags < 0 or not 1 <= rank < K:
        raise MethodIncompatibility(
            f"{FN}: lags={lags}, rank={rank} with {K} series; need at least two "
            "series, lags >= 0 and 1 <= rank < number of series.",
            recovery_hint="rank equal to the number of series is a VAR in levels "
            "(sp.bvar); rank 0 a VAR in differences.",
        )
    linear_only = {
        "beta_pattern": beta_pattern,
        "beta_prior": beta_prior,
        "beta_bounds": beta_bounds,
    }
    space_only = {
        "space_center": space_center,
        "coef_prior_var": coef_prior_var,
        "sigma_df": sigma_df,
        "sigma_scale": sigma_scale,
    }
    wrong = [
        k
        for k, v in (space_only if prior == "linear" else linear_only).items()
        if v is not None
    ]
    if prior == "linear":
        given = (("space_tau", space_tau, 1.0), ("shrink", shrink, 10.0))
        wrong += [k for k, v, default in given if v != default]
    if wrong:
        raise MethodIncompatibility(
            f"{FN}: {wrong} do not apply to prior={prior!r}.",
            recovery_hint=f"Use prior={'space' if prior == 'linear' else 'linear'!r}"
            " or drop them.",
        )
    dY, L, Z, inside, labels = _blocks(data, names, lags, case, exog, season)
    T, k1 = dY.shape[0], L.shape[1]
    ces = [f"_ce{j + 1}" for j in range(rank)]
    eqs = [f"D_{v}" for v in names]
    from .vecm import vec

    ml = vec(
        data, names, lags=lags, rank=rank, trend=case, exog=exog, season=season
    )  # fmt: skip
    ml_beta = ml.beta.loc[inside].to_numpy(dtype=float)
    pattern = _read_pattern(beta_pattern, inside, rank)
    free = np.argwhere(np.isnan(pattern.T))[:, ::-1]
    beta_names = [f"beta[{inside[i]},{ces[j]}]" for i, j in free]
    all_names = (
        beta_names
        + [f"alpha[{e},{c}]" for c in ces for e in eqs]
        + [f"{e}:{lab}" for e in eqs for lab in labels]
    )

    def row(b: np.ndarray, a: np.ndarray, G: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [b[free[:, 0], free[:, 1]], a.ravel(order="F"), G.ravel(order="F")]
        )

    info: Dict[str, Any] = {
        "rank": rank,
        "lags": lags,
        "trend": case,
        "prior": prior,
        "n_effective": T,
    }
    rate: Optional[float] = None
    if prior == "linear":
        pri = _limits(beta_prior, beta_names, "beta_prior", True)
        bnd = _limits(beta_bounds, beta_names, "beta_bounds", False)
        held = (~np.isnan(pattern)).sum(axis=0)
        for (_, j), nm in zip(free, beta_names):
            held[j] += nm in pri or (nm in bnd and bool(np.isfinite(bnd[nm]).all()))
        if (held < rank).any():
            raise MethodIncompatibility(
                f"{FN}: the columns of beta are not identified: each needs "
                f"{rank} elements that are fixed, or have a beta_prior or finite "
                f"beta_bounds; they have {held.tolist()}.",
                recovery_hint="Fix more elements (the default is the identity in "
                "the first rows), or use prior='space'.",
            )
        start, scale = _linear_start(ml, ml_beta, pattern, free)
        mdl = LinearBeta(dY, L, Z, pattern, beta_names, pri, bnd, start, scale)
        theta, rate = run_marginal(
            ctl,
            mdl,
            {
                "dY": dY,
                "L": L,
                "Z": Z,
                "pattern": np.nan_to_num(pattern, nan=1e99),
                "prior": [pri, bnd],
            },
            draws=draws,
            burnin=burnin,
            thin=thin,
            chains=chains,
            seed=seed,
            default_burnin=1000,
            support_text="inside beta_bounds",
        )
        label = "Metropolis mixture on beta, the rest drawn exactly"
        rng = np.random.default_rng(None if seed is None else [int(seed), 1])
        pieces, pis, sigmas = [], [], []
        for c, th in enumerate(theta):
            out = np.empty((len(th), len(all_names)))
            for i, t in enumerate(th):
                b, a, G, S = mdl.rest(rng, t)
                out[i] = row(b, a, G)
                pis.append(a @ b.T)
                sigmas.append(S)
            pieces.append(out)
        # the chain record is that of beta only
        ctl.map_rows(lambda u: np.column_stack([u, np.full((len(u), len(all_names) - u.shape[1]), np.nan)]))  # fmt: skip # noqa: E501
        stated = {
            "beta": (
                "fixed elements "
                + ("; N " + str(pri) if pri else "")
                + ("; bounds " + str(bnd) if bnd else "")
                + ("; flat otherwise" if len(pri) < len(beta_names) else "")
            ),
            "alpha, short run, Sigma": "p ~ |Sigma|^(-(K + 1) / 2)",
        }
    else:
        hyper = _space_prior(
            dY, L, Z, rank, space_center, space_tau, shrink, coef_prior_var,
            sigma_df, sigma_scale, k1, K,
        )  # fmt: skip
        q, _ = np.linalg.qr(ml_beta)
        S_start = hyper["S_ls"]
        ctl.setup(
            {"dY": dY, "L": L, "Z": Z, "rank": rank, "hyper": hyper},
            chains=chains,
            thin=thin,
            burnin=burnin,
            draws=draws,
            seed=seed,
            default_burnin=1000,
            make_rngs=lambda c: spawn_rngs(seed, c),
            exact=True,
        )
        cross = cross_products(dY, L, Z)
        pieces, pis, sigmas = [], [], []
        for c in range(ctl.chains):
            ctl.begin(c)
            rng = ctl.rngs[c]
            if ctl.starts[c] is not None:
                b, S = (np.array(v, dtype=float) for v in ctl.starts[c])
            else:
                b, S = q, S_start
                if ctl.chains > 1:
                    b, _ = np.linalg.qr(q + 0.2 * rng.standard_normal(q.shape))
            out = np.empty((draws, len(all_names)))
            burn = np.empty((ctl.burnin if ctl.keep_burnin else 0, len(all_names)))
            kept = 0
            for it in range(ctl.n_iter):
                b, a, G, S = kls_sweep(rng, dY, L, Z, b, S, hyper, cross)
                keep = it >= ctl.burnin and (it - ctl.burnin) % ctl.thin == 0
                if keep or it < len(burn):
                    head = b[:rank]
                    r_ = row(b @ np.linalg.inv(head), a @ head.T, G)
                    if keep:
                        out[kept] = r_
                        pis.append(a @ b.T)
                        sigmas.append(S)
                        kept += 1
                    else:
                        burn[it] = r_
            pieces.append(out)
            ctl.end(c, (b, S), burn=burn)
        label = "Gibbs with reparameterisation of the reduced rank"
        stated = {
            "space": (
                "uniform"
                if space_center is None or space_tau == 1.0
                else f"centred, tau = {space_tau:g}"
            ),
            "alpha": f"N(0, {shrink:g} (b'P^-1 b)^-1 (x) Sigma)",
            "short run": (
                "flat" if coef_prior_var is None else f"N(0, {coef_prior_var:g}) each"
            ),
            "Sigma": f"IW({hyper['df']:g}, sigma_scale)",
        }
    prev = ctl.prev
    n_pc = draws
    pi_new = np.array(pis).reshape(ctl.chains, n_pc, K, k1)
    sg_new = np.array(sigmas).reshape(ctl.chains, n_pc, K, K)
    old = None if prev is None else prev.chain
    pi_all = ctl.stack(
        list(pi_new), None if prev is None else prev._extras["pi"], old
    )  # fmt: skip
    sg_all = ctl.stack(
        list(sg_new), None if prev is None else prev._extras["sigma"], old
    )  # fmt: skip
    res: BayesVECMResult = assemble(
        BayesVECMResult,
        ctl,
        pieces,
        all_names,
        level=level,
        burnin=burnin,
        info=info,
        # the normalised beta has no moments under the prior on the space
        watch=None if prior == "linear" else all_names[len(beta_names) + K * rank :],
        stacklevel=4,
        model="vecm",
        formula=f"{', '.join(names)}: rank {rank}, {lags} lagged difference(s), "
        f"trend '{case}'",
        n_obs=T,
        sampler=label,
        acceptance_rate=rate,
        prior=stated,
        _model=None,
        _extras={"pi": pi_all, "sigma": sg_all},
    )
    med = res.table["median"].to_numpy()
    beta = pattern.copy()
    beta[free[:, 0], free[:, 1]] = med[: len(beta_names)]
    at = len(beta_names)
    res.beta = pd.DataFrame(beta, index=inside, columns=ces)
    res.alpha = pd.DataFrame(
        med[at : at + K * rank].reshape((K, rank), order="F"), index=eqs, columns=ces
    )
    res.pi = pd.DataFrame(pi_all.mean(axis=0), index=eqs, columns=inside)
    res.pi_sd = pd.DataFrame(pi_all.std(axis=0, ddof=1), index=eqs, columns=inside)
    res.sigma = pd.DataFrame(sg_all.mean(axis=0), index=eqs, columns=eqs)
    return res


def _linear_start(
    ml: Any, ml_beta: np.ndarray, pattern: np.ndarray, free: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Maximum likelihood estimate under the pattern's normalisation where it
    can be had by rotation, and the scale of each free element."""
    rank = pattern.shape[1]
    beta = np.where(np.isnan(pattern), 0.0, pattern)
    for j in range(rank):
        # the combination of the ML vectors closest to the fixed elements
        fix = ~np.isnan(pattern[:, j])
        w = _lstsq(ml_beta[fix], pattern[fix, j], rcond=None)[0]
        beta[~fix, j] = (ml_beta @ w)[~fix]
    start = beta[free[:, 0], free[:, 1]]
    se = ml.beta_se.to_numpy(dtype=float)
    per_row = np.array([np.nanmax(np.abs(r)) if np.isfinite(r).any() else np.nan for r in se])  # fmt: skip # noqa: E501
    size = np.nanmax(per_row[np.isfinite(per_row)]) if np.isfinite(per_row).any() else 1
    scale = np.array([per_row[i] if np.isfinite(per_row[i]) and per_row[i] > 0 else size for i, _ in free])  # fmt: skip # noqa: E501
    return start, np.maximum(scale, 1e-8)


def _space_prior(
    dY: np.ndarray,
    L: np.ndarray,
    Z: np.ndarray,
    rank: int,
    center: Any,
    tau: float,
    shrink: float,
    coef_var: Optional[float],
    df: Optional[float],
    scale: Any,
    k1: int,
    K: int,
) -> Dict[str, Any]:
    """Hyperparameters of the prior on the cointegrating space."""
    from ._bvar_priors import sigma_prior

    if not shrink > 0 or not 0.0 < tau <= 1.0:
        raise MethodIncompatibility(
            f"{FN}: shrink must be positive and space_tau in (0, 1]; got "
            f"{shrink!r} and {tau!r}.",
            recovery_hint="space_tau=1 is the uniform prior.",
        )
    if coef_var is not None and not coef_var > 0:
        raise MethodIncompatibility(
            f"{FN}: coef_prior_var must be positive; got {coef_var!r}.",
            recovery_hint="Leave it out for a flat prior.",
        )
    P_inv = np.eye(k1)
    if center is not None:
        H = np.asarray(center, dtype=float)
        H = H[:, None] if H.ndim == 1 else H
        if H.shape != (k1, rank) or _matrix_rank(H) < rank:
            raise MethodIncompatibility(
                f"{FN}: space_center must be a {k1} x {rank} matrix of full "
                f"column rank; got shape {H.shape}.",
                recovery_hint="One row per variable (then the restricted constant "
                "or trend), one column per relation.",
            )
        q, _ = np.linalg.qr(H)
        P_inv = q @ q.T + (np.eye(k1) - q @ q.T) / tau
    X = np.column_stack([L, Z])
    U = dY - X @ _lstsq(X, dY, rcond=None)[0]
    S_ls = U.T @ U / dY.shape[0]
    nu0, S0 = sigma_prior(df, scale, S_ls)
    return {
        "P_inv": P_inv,
        "nu": float(shrink),
        "g_prec": 0.0 if coef_var is None else 1.0 / float(coef_var),
        "df": nu0,
        "S0": S0,
        "S_ls": S_ls,
    }


__all__ = ["bayes_vecm", "BayesVECMResult"]
