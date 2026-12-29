"""
Hierarchical Bayes mixed logit: ``sp.bayes_mixlogit``.

Multinomial logit with a coefficient vector per decision maker, drawn from
a normal, a mixture of normals or a Dirichlet process mixture, with
optional regressors of the decision maker in the mean.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import linalg

from .._aliases import accepts_aliases
from .._input_validation import check_columns
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import AssumptionWarning, DataInsufficient, MethodIncompatibility
from ..output._lineage import records_provenance
from ._assemble import assemble
from ._chains import ChainRun
from ._core import check_mcmc_args, is_default, normal_prior, refuse_idle, spawn_rngs
from ._mixlogit_core import DISTRIBUTIONS, ChoicePanel, HBSampler
from ._mixlogit_result import BayesMixlogitResult
from ._mvn_core import HyperGrid, MixtureDraws, NormalMixture
from .choice import ConditionalLogitModel, as_names, choice_arrays
from .mvn_mix import _matrix, component_count

_WHO = "bayes_mixlogit"
KEEP_UNITS_LIMIT = 10_000_000


def _refuse_reused_cases(data: pd.DataFrame, chid: str, panel: Optional[str]) -> None:
    if panel is None or panel == chid:
        return
    if (data.groupby(chid)[panel].nunique() > 1).any():
        raise MethodIncompatibility(
            f"sp.{_WHO}: some values of {chid!r} appear under several "
            f"{panel!r}; the case identifier must be unique over the panel.",
            recovery_hint="Build it, for example data.groupby([panel, case])"
            ".ngroup().",
        )


def _unit_map(
    data: pd.DataFrame, chid: str, panel: Optional[str], cases: pd.Index
) -> np.ndarray:
    """Label of the decision maker of every case."""
    if panel is None or panel == chid:
        return np.asarray(cases)
    g = data.groupby(chid)[panel]
    return np.asarray(g.first().reindex(cases).to_numpy())


def _start_values(b: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Underlying normals that reproduce the pooled logit's coefficients."""
    out = np.clip(b, -5.0, 5.0)
    out[dist == 1] = np.log(np.maximum(out[dist == 1], 0.05))
    out[dist == 2] = np.maximum(out[dist == 2], 0.1)
    c = np.clip(b[dist == 3], 0.05, 0.95)
    out[dist == 3] = np.log(c / (1.0 - c))
    return out


@records_provenance("sp.bayes_mixlogit", record_defaults=("seed",))
@accepts_aliases(id="panel_id")
def bayes_mixlogit(
    data: pd.DataFrame,
    y: str,
    chid: str,
    x_fixed: Union[str, Sequence[str], None] = None,
    x_random: Union[str, Sequence[str], None] = None,
    random_dist: Optional[Mapping[str, str]] = None,
    panel_id: Optional[str] = None,
    alt: Optional[str] = None,
    constants: str = "none",
    base: Any = None,
    unit_regressors: Union[str, Sequence[str], None] = None,
    components: Union[int, str] = 1,
    alpha: Optional[float] = None,
    alpha_prior: Optional[Tuple[float, float]] = None,
    prior_mean: Any = 0.0,
    mean_precision: float = 0.01,
    scale_prior: Optional[Tuple[float, Any]] = None,
    learn_base: bool = False,
    delta_prior: Tuple[Any, Any] = (0.0, 0.01),
    fixed_prior: Tuple[Any, Any] = (0.0, 100.0),
    max_components: Optional[int] = None,
    draws: int = 10000,
    burnin: int = 5000,
    thin: int = 1,
    chains: int = 1,
    seed: Optional[int] = None,
    level: float = 0.95,
    keep_units: Optional[bool] = None,
    continue_from: Any = None,
    verbose: bool = False,
    keep_burnin: bool = False,
) -> BayesMixlogitResult:
    """Hierarchical Bayes mixed (random-coefficients) logit.

    Decision maker ``i`` values alternative ``j`` in case ``t`` at
    ``x_itj' b_i + w_itj' alpha + e`` with type-I extreme value ``e``. The
    vector ``b_i`` comes from a normal distribution, a mixture of normals
    or a Dirichlet process mixture. The Bayesian counterpart of
    :func:`statspai.mixlogit`, without simulated integrals; R
    ``bayesm::rhierMnlRwMixture`` and ``rhierMnlDP``, Train's hierarchical
    Bayes mixed logit.

    Parameters
    ----------
    data : DataFrame
        Long form: one row per case and alternative.
    y : str
        1 for the chosen alternative, 0 otherwise.
    chid : str
        Case (choice situation) identifier, unique over the whole panel.
    x_fixed : list of str, optional
        Variables with one coefficient for everybody.
    x_random : list of str
        Variables whose coefficient differs between decision makers.
    random_dist : dict, optional
        Distribution per random coefficient, as in ``sp.mixlogit``:
        ``'normal'`` (default), ``'lognormal'`` ``exp(b)``,
        ``'censored_normal'`` ``max(0, b)`` or ``'johnson_sb'``
        ``1 / (1 + exp(-b))``, with ``b`` the underlying normal. For a
        coefficient that must be negative change the sign of the variable.
    panel_id : str, optional
        Decision maker. Every case is its own when omitted.
    alt : str
        Column naming the alternatives.
    constants : {'none', 'fixed', 'random'}
        Alternative constants, for every alternative but ``base``.
    base : optional
        Base alternative; the first in sorted order by default.
    unit_regressors : list of str, optional
        Variables of the decision maker that shift the mean of every
        random coefficient (``Z`` in ``bayesm``); they are demeaned, so
        ``mean_<x>`` is the mean at their average. Coefficients are
        reported as ``<x>:<z>``.
    components : int or 'dp', default 1
        Number of normal components of the heterogeneity distribution, or
        ``'dp'`` for a Dirichlet process mixture.
    alpha : float, optional
        Weights ``Dirichlet(alpha, ..., alpha)``, 5 by default
        (``bayesm``), or the concentration of the process, 1 by default.
    alpha_prior : (shape, rate), optional
        Process only: Gamma prior of the concentration, then sampled.
    prior_mean, mean_precision
        ``mu_k | Sigma_k ~ N(prior_mean, Sigma_k / mean_precision)``. With
        several components the default 0.01 spreads an empty component so
        widely that decision makers rarely move into it, and the chain
        mixes slowly; raise it (to 1, say) when the effective sample sizes
        are low.
    scale_prior : (df, scale), optional
        ``Sigma_k ~ IW(df, scale)``. Default ``(K + 3, (K + 3) I)`` for
        ``K`` random coefficients, the default of ``bayesm``. It is on the
        scale of the coefficients, so measure the variables such that
        coefficients are of order one; a warning tells when the prior
        supplies more than a quarter of a variance.
    learn_base : bool, default False
        Process only: uniform hyperpriors for the base measure, as in
        :func:`statspai.bayes_mvn_mixture` (in units of the coefficients).
    delta_prior : (mean, precision)
        Normal prior of the coefficients of ``unit_regressors``.
    fixed_prior : (mean, variance)
        Normal prior of the coefficients of ``x_fixed`` and of fixed
        constants.
    max_components : int, optional
        Process only: cap on the number of occupied clusters.
    draws, burnin, thin, chains, seed, level
        As in :func:`statspai.bayes_regress`. The proposals adapt during
        the burn-in, so keep it at a thousand or more.
    keep_units : bool, optional
        Keep every draw of every decision maker's coefficients, needed for
        ``unit_coefficients()`` and ``predict()``. By default they are
        kept up to 10 million numbers.
    continue_from : BayesMixlogitResult, optional
        Extend the chains of an earlier fit; equal, draw for draw, to one
        longer run with the same burn-in.
    verbose : bool, default False
        Print a line when each chain starts and ends.
    keep_burnin : bool, default False
        Keep the burn-in iterations in ``result.burnin_draws``.

    Returns
    -------
    BayesMixlogitResult
        ``params`` has the fixed coefficients, the mean ``mean_<x>``,
        standard deviation ``sd_<x>`` and correlations ``corr(x1,x2)`` of
        the underlying normals in the population (of the whole mixture,
        so label switching does not matter; over the occupied clusters for
        a process), the coefficients of the unit
        regressors and, for a process, ``n_clusters`` and ``alpha``.

    Notes
    -----
    The units move by the random-walk Metropolis step of Rossi, Allenby
    and McCulloch (2005). Two further moves shift and rescale all units
    together with the parameters of their distribution; they keep the
    means and variances mixing when each unit has few choices.

    With few decision makers the prior of the covariance weighs heavily:
    ``sd_<x>`` is then pulled towards the prior, not towards zero.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame({"person": np.repeat(np.arange(60), 24),
    ...                   "case": np.repeat(np.arange(480), 3),
    ...                   "brand": np.tile(["a", "b", "c"], 480),
    ...                   "price": rng.normal(size=1440)})
    >>> b = rng.normal(-1.0, 0.7, 60)
    >>> u = b[d["person"]] * d["price"] + rng.gumbel(size=1440)
    >>> d["buy"] = (u == u.groupby(d["case"]).transform("max")).astype(int)
    >>> fit = sp.bayes_mixlogit(d, "buy", "case", x_random=["price"], alt="brand",
    ...                         panel_id="person", draws=500, burnin=500, seed=1)
    >>> list(fit.params.index)
    ['mean_price', 'sd_price']
    >>> bool(-1.4 < fit.params["mean_price"] < -0.6)
    True

    References
    ----------
    [@rossi2005bayesian], [@train2009discrete]
    """
    check_mcmc_args(draws, burnin, thin, chains)
    ctl = ChainRun(
        _WHO, continue_from=continue_from, verbose=verbose, keep_burnin=keep_burnin
    )
    if not 0.0 < level < 1.0:
        raise MethodIncompatibility(f"level must be in (0, 1); got {level}.")
    if constants not in ("none", "fixed", "random"):
        raise MethodIncompatibility(
            f"sp.{_WHO}: constants must be 'none', 'fixed' or 'random'; got "
            f"{constants!r}."
        )
    xr, xf = as_names(x_random), as_names(x_fixed)
    zs = as_names(unit_regressors)
    if not xr and constants != "random":
        raise MethodIncompatibility(
            f"sp.{_WHO}: x_random must name at least one variable.",
            recovery_hint="Without random coefficients use sp.bayes_clogit.",
        )
    both = sorted(set(xr) & set(xf))
    if both:
        raise MethodIncompatibility(
            f"sp.{_WHO}: {both} are in x_fixed and in x_random."
        )
    extra = ([panel_id] if panel_id else []) + zs
    if isinstance(data, pd.DataFrame):
        check_columns(
            data,
            {"panel_id": panel_id or chid, "unit_regressors": zs},
            function=f"sp.{_WHO}",
        )
        if chid in data.columns:
            _refuse_reused_cases(data, chid, panel_id)
    c = choice_arrays(
        data, y, xr + xf, None, chid, alt, base, constants != "none", _WHO, extra
    )
    n_const = len(c.names) - len(xr) - len(xf)
    at_const = list(range(len(c.names) - n_const, len(c.names)))
    random_at = list(range(len(xr))) + (at_const if constants == "random" else [])
    fixed_at = [j for j in range(len(c.names)) if j not in random_at]
    random = [c.names[j] for j in random_at]
    fixed = [c.names[j] for j in fixed_at]
    given = dict(random_dist or {})
    wrong = [v for v in given if v not in random]
    if wrong:
        raise MethodIncompatibility(
            f"sp.{_WHO}: random_dist names {wrong}, not random coefficients "
            f"({random})."
        )
    for v, kind in given.items():
        if kind not in DISTRIBUTIONS:
            raise MethodIncompatibility(
                f"sp.{_WHO}: random_dist[{v!r}] must be one of "
                f"{list(DISTRIBUTIONS)}; got {kind!r}."
            )
    dist = np.array([DISTRIBUTIONS.index(given.get(v, "normal")) for v in random])
    K, kf = len(random), len(fixed)

    # decision makers, and the rows in their order
    cases = pd.Index(np.sort(c.frame[chid].unique()))
    unit_code, units = pd.factorize(_unit_map(data, chid, panel_id, cases), sort=True)
    N = len(units)
    if N < K + 2:
        raise DataInsufficient(
            f"sp.{_WHO}: {N} decision makers for the distribution of {K} "
            "coefficients."
        )
    order = np.argsort(unit_code, kind="stable")
    n, J = c.present.shape
    at_row = [np.flatnonzero(c.present[t]) for t in order]
    case_ptr = np.r_[0, np.cumsum([len(a) for a in at_row])]
    rows_case = np.repeat(order, np.diff(case_ptr))
    rows_alt = np.concatenate(at_row)
    Xrow = c.X[rows_case, rows_alt]
    chosen = np.array(
        [
            p + int(np.searchsorted(a, c.chosen[t]))
            for p, a, t in zip(case_ptr[:-1], at_row, order)
        ]
    )
    per_unit = np.bincount(unit_code, minlength=N)
    Z, z_mean = np.zeros((N, 0)), np.zeros(0)
    if zs:
        g = data.dropna(subset=extra).groupby(panel_id or chid)[zs]
        if (g.nunique() > 1).any().any():
            raise MethodIncompatibility(
                f"sp.{_WHO}: unit_regressors must be constant within "
                f"{panel_id or chid!r}."
            )
        Z = g.first().reindex(units).to_numpy(dtype=float)
        z_mean = Z.mean(axis=0)
        Z = Z - z_mean
        if _matrix_rank(Z) < Z.shape[1]:
            raise MethodIncompatibility(
                f"sp.{_WHO}: the unit_regressors are collinear or constant."
            )
    panel = ChoicePanel(
        X=np.ascontiguousarray(Xrow[:, random_at]),
        W=np.ascontiguousarray(Xrow[:, fixed_at]),
        case_ptr=case_ptr.astype(np.int64),
        unit_ptr=np.r_[0, np.cumsum(per_unit)].astype(np.int64),
        chosen=chosen.astype(np.int64),
        Z=np.ascontiguousarray(Z),
        dist=dist.astype(np.int64),
    )

    # priors
    dp, cap = component_count(components, max_components, N, _WHO)
    default_delta = is_default(delta_prior[0], 0.0) and is_default(delta_prior[1], 0.01)
    default_fixed = is_default(fixed_prior[0], 0.0) and is_default(
        fixed_prior[1], 100.0
    )
    refuse_idle(
        _WHO,
        {
            "alpha": (alpha is not None and components == 1, "components= above one"),
            "base": (
                base is not None and constants == "none",
                "constants='fixed' or 'random'",
            ),
            "delta_prior": (not zs and not default_delta, "unit_regressors="),
            "fixed_prior": (
                not default_fixed and not xf and constants != "fixed",
                "x_fixed= or constants='fixed'",
            ),
        },
    )
    if not dp and (alpha_prior is not None or learn_base):
        raise MethodIncompatibility(
            f"sp.{_WHO}: alpha_prior and learn_base apply to components='dp' only."
        )
    if learn_base and scale_prior is not None:
        raise MethodIncompatibility(
            f"sp.{_WHO}: learn_base=True replaces scale_prior; pass one or the "
            "other."
        )
    weight = (1.0 if dp else 5.0) if alpha is None else float(alpha)
    if not weight > 0 or not mean_precision > 0:
        raise MethodIncompatibility(
            f"sp.{_WHO}: alpha and mean_precision must be positive."
        )
    if alpha_prior is not None and min(alpha_prior) <= 0:
        raise MethodIncompatibility(
            "sp.bayes_mixlogit: alpha_prior must be (shape, rate), both positive."
        )
    m0 = np.broadcast_to(np.asarray(prior_mean, float), (K,)).copy()
    if scale_prior is None:
        nu0, V0 = K + 3.0, (K + 3.0) * np.eye(K)
    else:
        nu0 = float(scale_prior[0])
        if nu0 <= K - 1:
            raise MethodIncompatibility(
                f"sp.{_WHO}: the df of scale_prior must exceed {K - 1}."
            )
        V0 = _matrix(scale_prior[1], K, "the scale of scale_prior")
    nz = len(zs)
    d_names = [f"{x}:{z}" for z in zs for x in random]
    delta0 = np.broadcast_to(np.asarray(delta_prior[0], float), (nz, K)).copy()
    delta_prec = (
        _matrix(delta_prior[1], nz * K, "the precision of delta_prior")
        if nz
        else np.zeros((0, 0))
    )
    f0, F0, F0inv = normal_prior(kf, fixed_prior[0], fixed_prior[1], fixed)

    pooled = ConditionalLogitModel(c.X, c.present, c.chosen, c.names, 0.0, 100.0)
    b_pool, cov_pool = pooled.mode()
    start_beta = _start_values(b_pool[random_at].copy(), dist)
    start_fixed = b_pool[fixed_at]
    fixed_cov = cov_pool[np.ix_(fixed_at, fixed_at)]
    if kf:
        fixed_cov = linalg.inv(linalg.inv(fixed_cov) + F0inv)
        fixed_cov = 0.5 * (fixed_cov + fixed_cov.T)

    pairs = [(a, b) for a in range(K) for b in range(a + 1, K)]
    names = fixed + [f"mean_{x}" for x in random] + [f"sd_{x}" for x in random]
    names += [f"corr({random[a]},{random[b]})" for a, b in pairs] + d_names
    watch = list(names)
    if cap > 1:
        names.append("n_clusters")
    if dp and alpha_prior is not None:
        names.append("alpha")
    if learn_base:
        names += ["base:a", "base:df", "base:v"]
    ia, ib = [a for a, _ in pairs], [b for _, b in pairs]

    ctl.setup(
        {
            "X": panel.X,
            "W": panel.W,
            "case_ptr": panel.case_ptr,
            "unit_ptr": panel.unit_ptr,
            "chosen": panel.chosen,
            "Z": Z,
            "dist": dist,
            "names": names,
            "components": "dp" if dp else cap,
            "cap": cap,
            "alpha": weight,
            "alpha_prior": alpha_prior,
            "m0": m0,
            "a": float(mean_precision),
            "nu0": nu0,
            "V0": V0,
            "learn_base": bool(learn_base),
            "delta0": delta0,
            "delta_prec": delta_prec,
            "f0": f0,
            "F0": F0,
        },
        chains=chains,
        thin=thin,
        burnin=burnin,
        draws=draws,
        seed=seed,
        default_burnin=5000,
        make_rngs=lambda m: spawn_rngs(seed, m),
        exact=True,
    )
    total = ctl.draws_per_chain * ctl.chains
    keep = total * N * K <= KEEP_UNITS_LIMIT if keep_units is None else bool(keep_units)
    pieces, unit_pieces, stores, accept = [], [], [], []
    share = np.zeros(K)
    capped = False
    for ch in range(ctl.chains):
        ctl.begin(ch)
        rng = ctl.rngs[ch]
        mix = NormalMixture(
            K,
            cap,
            dp,
            weight,
            m0,
            float(mean_precision),
            nu0,
            V0,
            alpha_prior,
            HyperGrid() if learn_base else None,
        )
        hb = HBSampler(panel, mix, delta0, delta_prec, f0, F0inv, fixed_cov)
        if ctl.continuing:
            hb.set_state(ctl.prev_state(ch))
        else:
            spread = 0.3 * rng.standard_normal(K) if ctl.chains > 1 else 0.0
            hb.start(rng, start_beta + spread, start_fixed)
        out = np.empty((draws, len(names)))
        burn = np.empty((ctl.burnin if ctl.keep_burnin else 0, len(names)))
        uu = np.empty((draws, N, K), np.float32) if keep else None
        store = MixtureDraws(K)
        kept, acc = 0, 0.0
        for it in range(ctl.n_iter):
            mu, Sigma = hb.sweep(rng, (it, ctl.burnin) if it < ctl.burnin else None)
            take = it >= ctl.burnin and (it - ctl.burnin) % ctl.thin == 0
            if it >= ctl.burnin:
                acc += hb.accept
            if not (take or it < len(burn)):
                continue
            mean, cov, draw = hb.moments(rng, mu, Sigma)
            sd = np.sqrt(np.diag(cov))
            row = np.concatenate(
                [hb.alpha, mean, sd, (cov / np.outer(sd, sd))[ia, ib], hb.Delta.ravel()]
            )
            tail: List[float] = []
            if cap > 1:
                tail.append(float(mix.occupied))
            if dp and alpha_prior is not None:
                tail.append(mix.alpha)
            if learn_base:
                tail += [mix.a, mix.nu, mix.V[0, 0] / mix.nu]
            row = np.r_[row, tail]
            if take:
                out[kept] = row
                store.add(*draw)
                if uu is not None:
                    uu[kept] = hb.beta
                dev = hb.beta - Z @ hb.Delta - mean
                prior_part = mix.occupied * np.diag(mix.V)
                share += prior_part / (prior_part + (dev**2).sum(axis=0))
                kept += 1
            else:
                burn[it] = row
        capped = capped or mix.capped
        pieces.append(out)
        stores.append(store)
        if uu is not None:
            unit_pieces.append(uu)
        accept.append(acc / max(ctl.n_iter - ctl.burnin, 1))
        ctl.end(ch, hb.get_state(), burn=burn, accept=accept[-1])
    share /= draws * ctl.chains
    prev = ctl.prev
    joined = MixtureDraws(K)
    beta_all = ctl.stack(unit_pieces) if keep else None
    if prev is None:
        for store in stores:
            joined = joined.joined(store)
    else:
        old = prev._hb
        per = len(prev.draws) // ctl.chains
        for ch, store in enumerate(stores):
            before = old["mix"].rows(ch * per, (ch + 1) * per)
            joined = joined.joined(before).joined(store)
        if keep and old["beta"] is not None:
            beta_all = ctl.stack(unit_pieces, old["beta"], prev.chain)
        else:
            beta_all = None
    info: Dict[str, Any] = {
        "n_units": N,
        "n_cases": int(n),
        "cases_per_unit": (int(per_unit.min()), int(per_unit.max())),
        "alternatives": [str(v) for v in c.levels],
        "base": str(c.state["base"]),
        "components": "dp" if dp else cap,
        "random_dist": {v: DISTRIBUTIONS[k] for v, k in zip(random, dist)},
        "prior_share": dict(zip(random, share.tolist())),
    }
    res: BayesMixlogitResult = assemble(
        BayesMixlogitResult,
        ctl,
        pieces,
        names,
        level=level,
        burnin=burnin,
        info=info,
        watch=watch,
        stacklevel=4,
        model="mixlogit",
        formula=f"{y} ~ " + " + ".join(c.names),
        n_obs=int(n),
        sampler="Metropolis within Gibbs, units and population moved jointly",
        acceptance_rate=float(np.mean(accept)),
        prior={
            "prior_mean": m0,
            "mean_precision": "U(0.01, 10)" if learn_base else mean_precision,
            "Sigma": "hyperprior" if learn_base else f"InvWishart({nu0:g}, scale)",
            "sigma_scale": None if learn_base else V0,
            "alpha": alpha_prior if alpha_prior is not None else weight,
            "delta_prior": delta_prior if nz else None,
            "fixed_prior": fixed_prior if kf else None,
        },
        _model=None,
        _choice=c,
        _hb={
            "random": random,
            "fixed": fixed,
            "random_at": random_at,
            "fixed_at": fixed_at,
            "dist": dist,
            "units": units,
            "panel": panel_id or chid,
            "case_unit": unit_code,
            "Z": Z,
            "z_names": zs,
            "z_mean": z_mean,
            "beta": beta_all,
            "mix": joined,
        },
    )
    if cap > 1:
        counts = res.draws["n_clusters"].astype(int).value_counts(normalize=True)
        info["n_clusters"] = counts.sort_index()
    notes = res.diagnostics_info["warnings"]
    heavy = {v: s for v, s in zip(random, share) if s > 0.25}
    if heavy and not learn_base:
        notes.append(
            f"sp.{_WHO}: the inverse-Wishart prior supplies "
            + ", ".join(
                f"{100 * s:.0f}% of the variance of {v}" for v, s in heavy.items()
            )
            + ". It is on the scale of the coefficients: measure the variables so "
            "that coefficients are of order one, or set scale_prior=."
        )
        warnings.warn(notes[-1], AssumptionWarning, stacklevel=2)
    if capped:
        notes.append(
            f"sp.{_WHO}: the process reached max_components={cap - 1} occupied "
            "clusters; raise max_components=."
        )
        warnings.warn(notes[-1], AssumptionWarning, stacklevel=2)
    object.__setattr__(
        res, "_citation_keys", ("rossi2005bayesian", "train2009discrete")
    )
    return res


__all__ = ["BayesMixlogitResult", "bayes_mixlogit"]
