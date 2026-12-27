"""
Mixtures of multivariate normals, finite or Dirichlet process:
``sp.bayes_mvn_mixture``.
"""

from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import linalg

from .._input_validation import check_columns
from ..exceptions import AssumptionWarning, DataInsufficient, MethodIncompatibility
from ..output._lineage import records_provenance
from ._assemble import assemble
from ._chains import ChainRun
from ._core import check_mcmc_args, spawn_rngs
from ._mvn_core import HyperGrid, MixtureDraws, NormalMixture, partition_summary
from .regress import BayesRegressResult


@dataclass
class BayesMVNMixtureResult(BayesRegressResult):
    """Posterior of a multivariate normal mixture.

    ``params`` holds the mean, variances and covariances of the mixture
    (the same whatever the labels of the components; over the occupied
    clusters for a Dirichlet process), the number of occupied components
    and, for a finite mixture, the weight, mean and
    covariance of every component in the order of the first variable's
    mean. ``model_info['cluster']`` is a point estimate of the partition.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=(120, 2)) + np.repeat([[-3, 0], [3, 0]], 60, axis=0)
    >>> d = pd.DataFrame(x, columns=["a", "b"])
    >>> fit = sp.bayes_mvn_mixture(d, draws=300, burnin=100, seed=1)
    >>> isinstance(fit, sp.BayesMVNMixtureResult)
    True
    >>> f = fit.density(pd.DataFrame({"a": [0.0, 3.0], "b": [0.0, 0.0]}))
    >>> bool(f["density"].iloc[1] > f["density"].iloc[0])
    True
    """

    _mix: Any = field(default=None, repr=False)

    def _design(self, data: Optional[pd.DataFrame]) -> np.ndarray:
        raise MethodIncompatibility(
            "sp.bayes_mvn_mixture: a mixture has no regression function to "
            "predict from.",
            recovery_hint="Use .density(points), .sample(n) or "
            ".model_info['cluster'].",
        )

    def _points(
        self, data: Any, columns: Optional[Sequence[str]]
    ) -> Tuple[List[int], np.ndarray, float]:
        names = self._mix["columns"]
        cols = (
            list(columns)
            if columns is not None
            else [c for c in names if c in getattr(data, "columns", names)]
        )
        unknown = [c for c in cols if c not in names]
        if unknown or not cols:
            raise MethodIncompatibility(
                f"sp.bayes_mvn_mixture: columns {unknown or cols} are not "
                f"variables of the mixture {names}."
            )
        dims = [names.index(c) for c in cols]
        pts = (
            data[cols].to_numpy(dtype=float)
            if isinstance(data, pd.DataFrame)
            else np.asarray(data, dtype=float).reshape(-1, len(cols))
        )
        scale = self._mix["scale"][dims]
        return (
            dims,
            (pts - self._mix["center"][dims]) / scale,
            float(np.log(scale).sum()),
        )

    def density(
        self,
        points: Any = None,
        columns: Optional[Union[str, Sequence[str]]] = None,
        level: Optional[float] = None,
        max_draws: int = 1000,
    ) -> pd.DataFrame:
        """Posterior mean density with its credible band.

        Parameters
        ----------
        points : DataFrame, array or None
            Where to evaluate it. A DataFrame with some of the variables
            gives their marginal density. ``None`` with one name in
            ``columns`` uses a grid of 200 points over the data.
        columns : str or list of str, optional
            Variables the columns of an array refer to.
        level : float, optional
            Mass of the band; the fit's level by default.
        max_draws : int, default 1000
            Posterior draws used, evenly spaced.
        """
        cols = [columns] if isinstance(columns, str) else columns
        if points is None:
            if cols is None or len(cols) != 1:
                raise MethodIncompatibility(
                    "density() without points needs one variable in columns=."
                )
            lo, hi = self._mix["range"][self._mix["columns"].index(cols[0])]
            pad = 0.15 * (hi - lo)
            points = pd.DataFrame({cols[0]: np.linspace(lo - pad, hi + pad, 200)})
        dims, pts, jac = self._points(points, cols)
        draws = self._mix["draws"]
        take = np.linspace(0, len(draws) - 1, min(max_draws, len(draws))).astype(int)
        f = np.exp(np.array([draws.logpdf(i, pts, dims) for i in take]) - jac)
        tail = 0.5 * (1.0 - (self.level if level is None else level))
        head = (
            points.reset_index(drop=True)
            if isinstance(points, pd.DataFrame)
            else pd.DataFrame(pts * self._mix["scale"][dims])
            + self._mix["center"][dims]
        )
        out = head.copy()
        out["density"] = f.mean(axis=0)
        out["lower"] = np.quantile(f, tail, axis=0)
        out["upper"] = np.quantile(f, 1.0 - tail, axis=0)
        return out

    def log_lik(
        self, data: Optional[pd.DataFrame] = None, index: Optional[Any] = None
    ) -> np.ndarray:
        """Log density of every row under every posterior draw (draws by
        rows), the input of ``sp.loo`` and ``sp.waic``."""
        data = self._mix["frame"] if data is None else data
        dims, pts, jac = self._points(data, self._mix["columns"])
        draws = self._mix["draws"]
        rows = np.arange(len(draws)) if index is None else np.asarray(index)
        return np.array([draws.logpdf(int(i), pts, dims) for i in rows]) - jac

    def sample(self, size: int = 1000, seed: Optional[int] = None) -> pd.DataFrame:
        """``size`` draws from the posterior predictive distribution."""
        rng = np.random.default_rng(seed)
        draws = self._mix["draws"]
        pick = np.bincount(rng.integers(0, len(draws), size=size), minlength=len(draws))
        x = np.concatenate(
            [draws.sample(rng, int(i), int(pick[i])) for i in np.flatnonzero(pick)]
        )
        x = rng.permutation(x) * self._mix["scale"] + self._mix["center"]
        return pd.DataFrame(x, columns=self._mix["columns"])


def _matrix(value: Any, p: int, what: str) -> np.ndarray:
    m = np.asarray(value, dtype=float)
    m = np.eye(p) * float(m) if m.ndim == 0 else np.diag(m) if m.ndim == 1 else m
    if m.shape != (p, p) or not np.allclose(m, m.T):
        raise MethodIncompatibility(
            f"{what} must be a positive number, a vector of {p} or a symmetric "
            f"{p} x {p} matrix."
        )
    try:
        linalg.cholesky(m)
    except linalg.LinAlgError as exc:
        raise MethodIncompatibility(f"{what} must be positive definite.") from exc
    return m


def component_count(components: Any, max_components: Any, n: int, who: str) -> Any:
    """``(dp, cap)`` from ``components`` and ``max_components``."""
    dp = isinstance(components, str)
    if dp and str(components).lower() != "dp":
        raise MethodIncompatibility(
            f"sp.{who}: components must be an integer or 'dp'; got {components!r}."
        )
    if not dp:
        if int(components) != components or int(components) < 1:
            raise MethodIncompatibility(
                f"sp.{who}: components must be a positive integer or 'dp'; got "
                f"{components!r}."
            )
        if max_components is not None:
            raise MethodIncompatibility(
                f"sp.{who}: max_components applies to components='dp' only."
            )
        return False, int(components)
    cap = min(n, 50) if max_components is None else int(max_components)
    if cap < 2:
        raise MethodIncompatibility(f"sp.{who}: max_components must be at least 2.")
    return True, cap + 1  # one empty slot for a new cluster


@records_provenance("sp.bayes_mvn_mixture", record_defaults=("seed",))
def bayes_mvn_mixture(
    data: pd.DataFrame,
    columns: Optional[Sequence[str]] = None,
    components: Union[int, str] = 2,
    alpha: float = 1.0,
    alpha_prior: Optional[Tuple[float, float]] = None,
    prior_mean: Any = None,
    mean_precision: float = 0.01,
    scale_prior: Optional[Tuple[float, Any]] = None,
    learn_base: bool = False,
    max_components: Optional[int] = None,
    draws: int = 5000,
    burnin: int = 1000,
    thin: int = 1,
    chains: int = 1,
    seed: Optional[int] = None,
    level: float = 0.95,
    continue_from: Any = None,
    verbose: bool = False,
    keep_burnin: bool = False,
) -> BayesMVNMixtureResult:
    """Bayesian mixture of multivariate normals, finite or Dirichlet process.

    ``x_i ~ N(mu_k, Sigma_k)`` with probability ``w_k``: a joint density
    estimate and a model-based clustering of several variables. R
    ``bayesm::rnmixGibbs`` (finite) and ``bayesm::rDPGibbs`` (process);
    the one-variable case with regressors is
    :func:`statspai.bayes_mixture`.

    Parameters
    ----------
    data : DataFrame
        One row per observation. Rows with a missing value in a used column
        are dropped with an ``AssumptionWarning``.
    columns : list of str, optional
        Variables of the mixture; every numeric column by default.
    components : int or 'dp', default 2
        Number of components (1 is the multivariate normal model), or
        ``'dp'`` for a Dirichlet process mixture, where the number of
        occupied components is inferred.
    alpha : float, default 1
        Finite mixture: the weights are ``Dirichlet(alpha, ..., alpha)``
        (``bayesm`` uses 5). Process: the concentration.
    alpha_prior : (shape, rate), optional
        Process only: Gamma prior of the concentration, then sampled.
    prior_mean : array, optional
        ``mubar`` in ``mu_k | Sigma_k ~ N(mubar, Sigma_k / a)``; the
        sample means by default.
    mean_precision : float, default 0.01
        ``a``: a component mean lies within about ten component standard
        deviations of ``mubar``.
    scale_prior : (df, scale), optional
        ``Sigma_k ~ IW(df, scale)``, mean ``scale / (df - p - 1)``. Default
        ``df = p + 3`` and a diagonal ``scale`` giving a prior mean of a
        quarter of each sample variance.
    learn_base : bool, default False
        Process only: give the base measure's ``a``, ``df`` and the scale
        of ``Sigma_k`` the uniform hyperpriors documented for
        ``bayesm::rDPGibbs`` (``a`` in [0.01, 10]; ``df = p - 1 + exp(s)``, ``s`` in
        [0.01, 3]; ``scale = df v D`` with ``v`` in [0.1, 4] and ``D`` the
        sample variances).
    max_components : int, optional
        Process only: cap on the number of occupied clusters; default
        ``min(n, 50)``.
    draws, burnin, thin, chains, seed, level
        As in :func:`statspai.bayes_regress`.
    continue_from : BayesMVNMixtureResult, optional
        Extend the chains of an earlier fit of the same data and prior;
        equal, draw for draw, to one longer run.
    verbose : bool, default False
        Print a line when each chain starts and ends.
    keep_burnin : bool, default False
        Keep the burn-in iterations in ``result.burnin_draws``.

    Returns
    -------
    BayesMVNMixtureResult
        ``density()``, ``sample()`` and ``log_lik()``; ``model_info`` has
        ``'n_clusters'`` (posterior distribution of the number of occupied
        components) and, up to 3000 observations, ``'similarity'`` and
        ``'cluster'`` as in :func:`statspai.bayes_mixture`.

    Notes
    -----
    Component labels are not identified. The mixture's mean and covariance,
    the density and the similarity matrix do not depend on them; the
    entries of single components are ordered by the mean of the first
    variable within each draw.

    The allocations move with the component parameters integrated out
    (Neal 2000, algorithm 3), where ``bayesm`` conditions on them; the
    posterior is the same.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=(120, 2)) + np.repeat([[-3, 0], [3, 0]], 60, axis=0)
    >>> d = pd.DataFrame(x, columns=["a", "b"])
    >>> fit = sp.bayes_mvn_mixture(d, components=2, draws=300, burnin=100, seed=1)
    >>> list(fit.params.index)[:5]
    ['mean(a)', 'mean(b)', 'var(a)', 'var(b)', 'cov(a,b)']
    >>> truth = np.repeat([1, 2], 60)
    >>> bool((fit.model_info["cluster"] == truth).mean() > 0.95)
    True

    References
    ----------
    [@neal2000markov], [@escobar1995bayesian], [@rossi2005bayesian]
    """
    check_mcmc_args(draws, burnin, thin, chains)
    ctl = ChainRun(
        "bayes_mvn_mixture",
        continue_from=continue_from,
        verbose=verbose,
        keep_burnin=keep_burnin,
    )
    if not 0.0 < level < 1.0:
        raise MethodIncompatibility(f"level must be in (0, 1); got {level}.")
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            "sp.bayes_mvn_mixture: data must be a pandas DataFrame; got "
            f"{type(data).__name__}."
        )
    if columns is None:
        cols = [str(c) for c in data.select_dtypes("number").columns]
    else:
        cols = [columns] if isinstance(columns, str) else [str(c) for c in columns]
    if not cols or len(set(cols)) < len(cols):
        raise MethodIncompatibility(
            "sp.bayes_mvn_mixture: columns= must name at least one numeric "
            "column, each once."
        )
    check_columns(data, {"columns": cols}, function="sp.bayes_mvn_mixture")
    frame = data[cols].astype(float)
    frame = frame[np.isfinite(frame).all(axis=1)]
    if len(frame) < len(data):
        warnings.warn(
            f"sp.bayes_mvn_mixture: {len(data) - len(frame)} of {len(data)} rows "
            "with missing values were dropped.",
            AssumptionWarning,
            stacklevel=2,
        )
    raw = frame.to_numpy()
    n, p = raw.shape
    if n < p + 2:
        raise DataInsufficient(
            f"sp.bayes_mvn_mixture: {n} observations for {p} variables."
        )
    center, scale = raw.mean(axis=0), raw.std(axis=0, ddof=1)
    moves = scale > 1e-12 * np.abs(raw).max(axis=0)
    if not moves.all():
        raise MethodIncompatibility(
            "sp.bayes_mvn_mixture: "
            f"{[c for c, m in zip(cols, moves) if not m]} do not vary."
        )
    dp, cap = component_count(components, max_components, n, "bayes_mvn_mixture")
    if not alpha > 0 or not mean_precision > 0:
        raise MethodIncompatibility(
            "sp.bayes_mvn_mixture: alpha and mean_precision must be positive."
        )
    if not dp and (alpha_prior is not None or learn_base):
        raise MethodIncompatibility(
            "sp.bayes_mvn_mixture: alpha_prior and learn_base apply to "
            "components='dp' only."
        )
    if alpha_prior is not None and min(alpha_prior) <= 0:
        raise MethodIncompatibility(
            "sp.bayes_mvn_mixture: alpha_prior must be (shape, rate), both positive."
        )
    if learn_base and scale_prior is not None:
        raise MethodIncompatibility(
            "sp.bayes_mvn_mixture: learn_base=True replaces scale_prior and "
            "mean_precision; pass one or the other."
        )
    x = np.ascontiguousarray((raw - center) / scale)
    m0 = np.zeros(p)
    if prior_mean is not None:
        m0 = (np.broadcast_to(np.asarray(prior_mean, float), (p,)) - center) / scale
    if scale_prior is None:
        nu0, V0 = p + 3.0, 0.5 * np.eye(p)
    else:
        nu0 = float(scale_prior[0])
        if nu0 <= p - 1:
            raise MethodIncompatibility(
                f"sp.bayes_mvn_mixture: the df of scale_prior must exceed {p - 1}."
            )
        V0 = _matrix(scale_prior[1], p, "the scale of scale_prior")
        V0 = V0 / np.outer(scale, scale)
    pairs = [(a, b) for a in range(p) for b in range(a + 1, p)]
    names = [f"mean({c})" for c in cols] + [f"var({c})" for c in cols]
    names += [f"cov({cols[a]},{cols[b]})" for a, b in pairs]
    n_moment = len(names)
    names.append("n_clusters")
    if dp and alpha_prior is not None:
        names.append("alpha")
    if dp and learn_base:
        names += ["base:a", "base:df", "base:v"]
    by_component = not dp and cap > 1
    if by_component:
        names += [f"weight[{k + 1}]" for k in range(cap)]
        for k in range(cap):
            tag = f"comp{k + 1}:"
            names += [f"{tag}mean({c})" for c in cols]
            names += [f"{tag}var({c})" for c in cols]
            names += [f"{tag}cov({cols[a]},{cols[b]})" for a, b in pairs]
    ss = np.outer(scale, scale)
    ia, ib = [a for a, _ in pairs], [b for _, b in pairs]

    def flat_moments(mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
        cov = cov * ss
        return np.concatenate([mean * scale + center, np.diag(cov), cov[ia, ib]])

    ctl.setup(
        {
            "x": raw,
            "columns": cols,
            "components": "dp" if dp else cap,
            "cap": cap,
            "alpha": float(alpha),
            "alpha_prior": alpha_prior,
            "m0": m0,
            "a": float(mean_precision),
            "nu0": nu0,
            "V0": V0,
            "learn_base": bool(learn_base),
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
    pieces, z_pieces, stores = [], [], []
    capped = False
    for ch in range(ctl.chains):
        ctl.begin(ch)
        rng = ctl.rngs[ch]
        mix = NormalMixture(
            p,
            cap,
            dp,
            float(alpha),
            m0,
            float(mean_precision),
            nu0,
            V0,
            alpha_prior,
            HyperGrid() if learn_base else None,
        )
        if ctl.continuing:
            mix.set_state(ctl.prev_state(ch))
        else:
            mix.start(x, 4 + ch)
        out = np.empty((draws, len(names)))
        zs = np.empty((draws, n), np.int16)
        burn = np.empty((ctl.burnin if ctl.keep_burnin else 0, len(names)))
        store = MixtureDraws(p)
        kept = 0
        for it in range(ctl.n_iter):
            mix.sweep(rng, x)
            keep = it >= ctl.burnin and (it - ctl.burnin) % ctl.thin == 0
            # What a kept burn-in row reports is drawn from a copy of the
            # generator, so that keeping the burn-in leaves the chain alone.
            spare = copy.deepcopy(rng) if it < len(burn) else rng
            if keep or mix.hyper is not None:
                mu, Sigma = mix.components(rng, x)
                mix.update_hyper(rng, mu, Sigma)
            else:
                mix.update_hyper(rng, np.empty((0, p)), np.empty((0, p, p)))
                if it < len(burn):
                    mu, Sigma = mix.components(spare, x)
            if not (keep or it < len(burn)):
                continue
            dist = mix.distribution(spare, mu, Sigma)
            row = np.empty(len(names))
            row[:n_moment] = flat_moments(*mix.moments(mu, Sigma, dist))
            row[n_moment] = mix.occupied
            at = n_moment + 1
            if dp and alpha_prior is not None:
                row[at] = mix.alpha
                at += 1
            if dp and learn_base:
                row[at : at + 3] = mix.a, mix.nu, mix.V[0, 0] / mix.nu
            if by_component:
                w, mus, covs = dist
                rank = np.argsort(mus[:, 0])
                row[at : at + cap] = w[rank]
                row[at + cap :] = np.concatenate(
                    [flat_moments(mus[k], covs[k]) for k in rank]
                )
            if keep:
                out[kept], zs[kept] = row, mix.z
                store.add(*dist)
                kept += 1
            else:
                burn[it] = row
        capped = capped or mix.capped
        pieces.append(out)
        z_pieces.append(zs)
        stores.append(store)
        ctl.end(ch, mix.get_state(), burn=burn)
    prev = ctl.prev
    joined = MixtureDraws(p)
    if prev is None:
        z_all = ctl.stack(z_pieces)
        for store in stores:
            joined = joined.joined(store)
    else:
        z_all = ctl.stack(z_pieces, prev._extras["allocations"], prev.chain)
        per = len(prev.draws) // ctl.chains
        for ch, store in enumerate(stores):
            old = prev._mix["draws"].rows(ch * per, (ch + 1) * per)
            joined = joined.joined(old).joined(store)
    info: Dict[str, Any] = {"components": "dp" if dp else cap, "variables": cols}
    res: BayesMVNMixtureResult = assemble(
        BayesMVNMixtureResult,
        ctl,
        pieces,
        names,
        level=level,
        burnin=burnin,
        info=info,
        watch=names[:n_moment],
        stacklevel=4,
        model="mvn_mixture",
        formula=" + ".join(cols),
        n_obs=n,
        sampler="collapsed Gibbs over the allocations",
        acceptance_rate=None,
        prior={
            "weights": (
                f"Dirichlet process, alpha {alpha if alpha_prior is None else 'Gamma'}"
                if dp
                else f"Dirichlet({alpha:g}, ..., {alpha:g})"
            ),
            "alpha_prior": alpha_prior,
            "prior_mean": m0 * scale + center,
            "mean_precision": "U(0.01, 10)" if learn_base else mean_precision,
            "Sigma": "hyperprior" if learn_base else f"InvWishart({nu0:g}, scale)",
            "sigma_scale": None if learn_base else V0 * ss,
        },
        _model=None,
        _extras={"allocations": z_all},
        _mix={
            "draws": joined,
            "columns": cols,
            "center": center,
            "scale": scale,
            "range": np.column_stack([raw.min(axis=0), raw.max(axis=0)]),
            "frame": frame,
        },
    )
    counts = res.draws["n_clusters"].astype(int).value_counts(normalize=True)
    info["n_clusters"] = counts.sort_index()
    if n <= 3000 and cap > 1:
        sim, lab = partition_summary(z_all, raw[:, 0])
        info["similarity"] = sim
        info["cluster"] = pd.Series(lab, index=frame.index, name="cluster")
    if capped:
        text = (
            f"sp.bayes_mvn_mixture: the process reached max_components={cap - 1} "
            "occupied clusters; the posterior is truncated there. Raise "
            "max_components=."
        )
        res.diagnostics_info["warnings"].append(text)
        warnings.warn(text, AssumptionWarning, stacklevel=2)
    keys = ["rossi2005bayesian", "neal2000markov"]
    if dp:
        keys.append("escobar1995bayesian")
    object.__setattr__(res, "_citation_keys", tuple(keys))
    return res


__all__ = ["BayesMVNMixtureResult", "bayes_mvn_mixture"]
