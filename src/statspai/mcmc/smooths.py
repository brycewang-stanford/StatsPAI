"""Bayesian generalised additive models: ``sp.bayes_gam``."""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from typing import Any, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import linalg, sparse
from scipy.integrate import IntegrationWarning

from .._frame_input import accepts_frames
from .._input_validation import check_columns, require_finite
from ..core.utils import create_design_matrices
from ..exceptions import DataInsufficient, MethodIncompatibility
from ..output._lineage import records_provenance
from ._assemble import assemble
from ._chains import ChainRun
from ._core import check_mcmc_args
from ._lgm import Effect, Hyper, LatentGaussian, log_precision
from ._lgm_fit import run_field
from .nested_laplace import check_family_options, make_likelihood
from .regress import BayesRegressResult

_LOG_2PI = float(np.log(2.0 * np.pi))
_FAMILIES = ("gaussian", "binomial", "poisson", "nbinomial")


@dataclass
class _Parts:
    """What a fitted model needs to rebuild its linear predictor."""

    gam: Any  # the GAMResult holding the design
    lik: Any
    A: np.ndarray
    offset: np.ndarray
    offset_name: Optional[str]
    index: pd.Index


@dataclass
class BayesGAMResult(BayesRegressResult):
    """Posterior of an additive model fitted by :func:`bayes_gam`.

    Everything of :class:`BayesRegressResult`, where the reported
    parameters are the parametric coefficients, the standard deviation of
    each smooth (``sd:s(x)``) and the likelihood's own (``sigma``,
    ``size``).

    Attributes
    ----------
    smooth_terms : pd.DataFrame
        One row per smooth: the number of basis functions, the posterior
        of its standard deviation and the posterior mean of its effective
        degrees of freedom (one is a straight line).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x = np.linspace(0, 1, 100)
    >>> d = pd.DataFrame({"x": x, "y": np.sin(6 * x) + rng.normal(0, 0.3, 100)})
    >>> fit = sp.bayes_gam("y ~ s(x)", d, draws=500, burnin=200, seed=1)
    >>> isinstance(fit, sp.BayesGAMResult)
    True
    >>> fit.partial("s(x)").columns.tolist()
    ['x', 'fit', 'se', 'lower', 'upper']
    """

    smooth_terms: pd.DataFrame = field(default_factory=pd.DataFrame)
    _field: Any = field(default=None, repr=False)
    _theta: Any = field(default=None, repr=False)
    _parts: Any = field(default=None, repr=False)

    _citation_keys = ("lang2004bayesian", "wood2017generalized")

    def _rows(self, data: Optional[pd.DataFrame]) -> Tuple[np.ndarray, np.ndarray]:
        p = self._parts
        if data is None:
            return p.A, p.offset
        A = p.gam._design(data)
        if p.offset_name is None:
            return A, np.zeros(len(data))
        check_columns(data, {"offset": p.offset_name}, function="predict")
        return A, data[p.offset_name].to_numpy(dtype=float)

    def posterior_linpred(
        self, data: Optional[pd.DataFrame] = None, index: Optional[Any] = None
    ) -> np.ndarray:
        """Draws of the additive predictor: draws by rows."""
        A, off = self._rows(data)
        b = self._field if index is None else self._field[np.asarray(index)]
        return np.asarray(b @ A.T + off)

    def posterior_epred(
        self, data: Optional[pd.DataFrame] = None, index: Optional[Any] = None
    ) -> np.ndarray:
        """Draws of the expected outcome: the probability of a success, the
        rate per unit of exposure, or the mean."""
        return np.asarray(self._parts.lik.mean(self.posterior_linpred(data, index)))

    def posterior_predict(
        self,
        data: Optional[pd.DataFrame] = None,
        draws: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """Draws of new outcomes (one trial, unit exposure for new data)."""
        total = len(self._field)
        idx = np.arange(total)
        if draws is not None:
            if not 1 <= int(draws) <= total:
                raise MethodIncompatibility(
                    f"draws must be between 1 and {total}; got {draws}."
                )
            idx = np.unique(np.linspace(0, total - 1, int(draws)).round().astype(int))
        rng = np.random.default_rng(seed)
        mu = self.posterior_epred(data, idx)
        lik = self._parts.lik
        own = data is None
        t = self._theta[idx][:, :1]
        if lik.name == "gaussian":
            w = lik.w if own else 1.0
            return np.asarray(rng.normal(mu, np.exp(-0.5 * t) / np.sqrt(w)))
        if lik.name == "binomial":
            return np.asarray(rng.binomial(lik.n.astype(int) if own else 1, mu))
        if lik.name == "poisson":
            return np.asarray(rng.poisson(mu * (lik.e if own else 1.0)))
        size = np.exp(t)
        mu = mu * (np.exp(lik.loge) if own else 1.0)
        return np.asarray(
            rng.poisson(rng.gamma(np.broadcast_to(size, mu.shape)) * mu / size)
        )

    def log_lik(
        self, data: Optional[pd.DataFrame] = None, index: Optional[Any] = None
    ) -> np.ndarray:
        """Log density of every observation under every draw."""
        if data is not None:
            raise MethodIncompatibility(
                "log_lik: the pointwise likelihood is kept for the estimation "
                "sample only."
            )
        eta = self.posterior_linpred(None, index)
        th = self._theta if index is None else self._theta[np.asarray(index)]
        return np.vstack([self._parts.lik.logp(e, t) for e, t in zip(eta, th)])

    @accepts_frames
    def predict(
        self,
        data: Optional[pd.DataFrame] = None,
        what: str = "mean",
        level: Optional[float] = None,
    ) -> Union[np.ndarray, pd.DataFrame]:
        """Posterior of the expected outcome at the rows of ``data``.

        Parameters
        ----------
        data : DataFrame, optional
            New data; the estimation sample when omitted.
        what : {'mean', 'interval', 'linear', 'draws'}
            Posterior mean, the mean with its credible interval, the mean
            of the additive predictor, or the draws.
        level : float, optional
            Mass of the interval.
        """
        if what == "linear":
            return np.asarray(self.posterior_linpred(data).mean(axis=0))
        if what not in ("mean", "interval", "draws"):
            raise MethodIncompatibility(
                f"what must be 'mean', 'interval', 'linear' or 'draws'; got {what!r}."
            )
        mu = self.posterior_epred(data)
        if what == "draws":
            return mu
        if what == "mean":
            return np.asarray(mu.mean(axis=0))
        lo = (1.0 - (self.level if level is None else float(level))) / 2.0
        return pd.DataFrame(
            {
                "mean": mu.mean(axis=0),
                "lower": np.quantile(mu, lo, axis=0),
                "upper": np.quantile(mu, 1.0 - lo, axis=0),
            },
            index=self._parts.index if data is None else data.index,
        )

    def partial(
        self,
        term: Optional[str] = None,
        grid: Optional[Any] = None,
        level: Optional[float] = None,
    ) -> pd.DataFrame:
        """Posterior of one smooth on a grid: mean, sd and pointwise
        credible band, on the scale of the link. ``term`` is a label such
        as ``"s(x)"`` or the variable; the first smooth by default."""
        sms = self._parts.gam._smooths
        match = [s for s in sms if term is None or term in (s.label, s.var)]
        if not match:
            raise MethodIncompatibility(
                f"bayes_gam: no smooth term {term!r}; the model has "
                f"{[s.label for s in sms]}."
            )
        sm = match[0]
        frame, Z = sm.partial_frame(grid)
        f = self._field[:, sm.cols] @ Z.T
        lo = (1.0 - (self.level if level is None else float(level))) / 2.0
        out = frame.reset_index(drop=True)
        out["fit"] = f.mean(axis=0)
        out["se"] = f.std(axis=0, ddof=1)
        out["lower"] = np.quantile(f, lo, axis=0)
        out["upper"] = np.quantile(f, 1.0 - lo, axis=0)
        return out

    def summary(self) -> str:
        text = super().summary()
        tab = self.smooth_terms.to_string(index=False, float_format="{:.4g}".format)
        return f"{text}\n\nSmooth terms\n{tab}"


def _smooth_effect(sm: Any, Z: np.ndarray, prior: Any, slope_sd: float) -> Effect:
    """The block of one smooth. Each penalty is scaled so that the part of
    the function it governs has, under the prior, an average variance over
    the sample of one: the reported ``sd`` is the typical size of that part
    on the link scale. The functions without penalty (the straight line)
    get a normal prior with standard deviation ``slope_sd`` for a function
    of unit root mean square."""
    S = [root.T @ root for root in sm.roots]
    m = S[0].shape[0]
    if sm.kind == "re":
        S = [np.eye(m)]
        scaled = S
    else:
        scaled = []
        for s in S:
            G = linalg.pinvh(0.5 * (s + s.T))
            avg = float(np.einsum("ij,jk,ik->i", Z, G, Z).mean())
            scaled.append(s * avg)
    total = sum(scaled)
    ev, U = np.linalg.eigh(0.5 * (total + total.T))
    null = U[:, ev <= 1e-9 * ev.max()]
    rng_ = U[:, ev > 1e-9 * ev.max()]
    parts: List[Any] = [np.asarray(s) for s in scaled]
    const = 0.0
    if null.shape[1]:
        rms = (Z @ null).T @ (Z @ null) / len(Z)
        P = null @ rms @ null.T / slope_sd**2
        parts.append(P)
        const = 0.5 * float(np.linalg.slogdet(rms / slope_sd**2)[1])
    J = len(scaled)
    proj = [rng_.T @ s @ rng_ for s in scaled]
    r = rng_.shape[1]
    gdet = float(np.linalg.slogdet(proj[0])[1]) if J == 1 else 0.0

    def coefs(t: np.ndarray) -> np.ndarray:
        c = np.exp(t)
        return np.append(c, 1.0) if len(parts) > J else c

    def half(t: np.ndarray) -> float:
        if J == 1:
            return const + 0.5 * (r * float(t[0]) + gdet)
        K = sum(np.exp(a) * p for a, p in zip(t, proj))
        return const + 0.5 * float(np.linalg.slogdet(K)[1])

    names = (
        [f"sd:{sm.label}"] if J == 1 else [f"sd:{sm.label}.{j + 1}" for j in range(J)]
    )
    hypers: List[Hyper] = []
    for nm in names:
        h = log_precision(nm, prior, nm)
        hypers.append(
            Hyper(
                nm,
                h.log_prior,
                lambda t: np.exp(-0.5 * np.asarray(t, dtype=float)),
                h.start,
                h.prior_text,
            )
        )
    return Effect(
        label=sm.label,
        levels=list(range(m)),
        parts=parts,
        coefs=coefs,
        half_logdet=half,
        rank=m,
        hypers=hypers,
        model="smooth",
    )


@records_provenance("sp.bayes_gam", record_defaults=("seed",))
def bayes_gam(
    formula: str,
    data: pd.DataFrame,
    family: Literal["gaussian", "binomial", "poisson", "nbinomial"] = "gaussian",
    trials: Optional[str] = None,
    exposure: Optional[str] = None,
    offset: Optional[str] = None,
    k: int = 10,
    prior_scale: float = 2.5,
    smooth_prior: Sequence[Any] = ("exponential", 1.0),
    family_prior: Optional[Sequence[Any]] = None,
    draws: int = 4000,
    burnin: int = 1000,
    thin: int = 1,
    chains: int = 1,
    seed: Optional[int] = None,
    level: float = 0.95,
    continue_from: Optional[BayesGAMResult] = None,
    verbose: bool = False,
    keep_burnin: bool = False,
) -> BayesGAMResult:
    """Bayesian generalised additive model.

    Penalised splines whose smoothing variances are sampled together with
    the coefficients, so that every band and prediction carries the
    uncertainty about how wiggly the curves are. The model of R
    ``rstanarm::stan_gamm4`` and of ``mgcv::jagam``; the Bayesian
    counterpart of :func:`statspai.gam`, with the same formula.

    Parameters
    ----------
    formula : str
        As in :func:`statspai.gam`: ``"y ~ z + s(x, k=12) + s(g, bs='re')"``.
        ``s(x)`` is a cubic P-spline with a second-order penalty,
        ``bs='tp'`` a thin plate regression spline, ``bs='re'`` a random
        effect, ``s(x, by=g)`` one curve per level and ``te(x, z)`` a
        tensor product.
    data : DataFrame
        Rows with a missing value in a variable of the model are dropped.
    family : {'gaussian', 'binomial', 'poisson', 'nbinomial'}
        With identity, logit and log links.
    trials : str, optional
        Column with the number of trials of a binomial outcome.
    exposure : str, optional
        Positive column multiplying the rate of a count model.
    offset : str, optional
        Column added to the linear predictor.
    k : int
        Basis size of the smooths that do not set their own.
    prior_scale : float
        Coefficients of the parametric terms have independent normal priors
        with standard deviation ``prior_scale * s_y / sd(x)``, where ``s_y``
        is the standard deviation of a gaussian outcome and one otherwise;
        the same scale applies to the straight-line part of a smooth, per
        unit of its root mean square. The constant has a flat prior.
    smooth_prior : tuple
        Prior of the standard deviation of each smooth, in units of
        ``s_y``: ``("exponential", rate)``, ``("half_cauchy", scale)``,
        ``("half_normal", scale)`` or ``("pc", u, a)`` for
        ``P(sd > u) = a``. The penalty is scaled so that this standard
        deviation is the typical size of the curved part of the function
        (of the effects themselves for ``bs='re'``).
    family_prior : tuple, optional
        Prior of the residual standard deviation, default
        ``("exponential", 1)`` in units of ``s_y``, or of the negative
        binomial size, default ``("gamma", 1, 0.1)``.
    draws, burnin, thin, chains, seed, level
        As in :func:`statspai.bayes_regress`.
    continue_from : BayesGAMResult, optional
        Extend the chains of an earlier fit of the same model without a new
        burn-in.
    verbose : bool, default False
        Print a line when each chain starts and ends.
    keep_burnin : bool, default False
        Keep the burn-in iterations in ``result.burnin_draws``.

    Returns
    -------
    BayesGAMResult
        ``partial()`` for the curves, ``predict()``, ``posterior_predict()``
        and ``log_lik()`` (for ``sp.loo``).

    Notes
    -----
    The smoothing variances and all coefficients are updated in one
    Metropolis-Hastings block whose proposal is the Gaussian approximation
    of the coefficients at the proposed variances, followed by an elliptical
    slice move of the coefficients; with a gaussian outcome the coefficients
    are drawn exactly. The curves are centred over the sample.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x = rng.uniform(0, 1, 150)
    >>> d = pd.DataFrame({"x": x, "z": rng.normal(size=150)})
    >>> d["y"] = rng.poisson(np.exp(0.5 * d["z"] + np.sin(6 * x)))
    >>> fit = sp.bayes_gam("y ~ z + s(x)", d, family="poisson",
    ...                    draws=400, burnin=200, seed=1)
    >>> list(fit.params.index)
    ['Intercept', 'z', 'sd:s(x)']
    >>> bool(abs(fit.params["z"] - 0.5) < 0.3)
    True

    References
    ----------
    [@lang2004bayesian; @wood2017generalized; @knorrheld2002block]
    """
    from ..regression.gam import gam

    fam = {"normal": "gaussian", "negbin": "nbinomial", "logit": "binomial"}.get(
        str(family), str(family)
    )
    if fam not in _FAMILIES:
        raise MethodIncompatibility(
            f"sp.bayes_gam: family must be one of {list(_FAMILIES)}; got {family!r}.",
            recovery_hint=f"Choose a family from {list(_FAMILIES)}.",
        )
    check_mcmc_args(draws, burnin, thin, chains)
    if not 0.0 < level < 1.0:
        raise MethodIncompatibility(f"level must be in (0, 1); got {level}.")
    if not prior_scale > 0:
        raise MethodIncompatibility(
            f"sp.bayes_gam: prior_scale must be positive; got {prior_scale}."
        )
    ctl = ChainRun(
        "bayes_gam",
        continue_from=continue_from,
        verbose=verbose,
        keep_burnin=keep_burnin,
    )
    if "~" not in formula or not re.search(r"\b(s|te)\(", formula):
        raise MethodIncompatibility(
            "sp.bayes_gam: the formula has no smooth term s(x).",
            recovery_hint="Use sp.bayes_regress for a model without smooths.",
        )
    check_family_options("bayes_gam", fam, trials, exposure, family_prior)
    extra = {"trials": trials, "exposure": exposure, "offset": offset}
    named = [v for v in extra.values() if v]
    check_columns(data, {a: v for a, v in extra.items() if v}, function="sp.bayes_gam")
    words = set(re.findall(r"[^\W\d][\w.]*", formula)) | set(
        re.findall(r"`([^`]+)`|Q\([\"']([^\"']+)", formula)
    )
    flat = {w for t in words for w in (t if isinstance(t, tuple) else (t,))}
    cols = [c for c in data.columns if c in flat or c in named]
    used = data.loc[data[cols].notna().all(axis=1)]
    if len(used) < 3:
        raise DataInsufficient(f"sp.bayes_gam: {len(used)} complete rows.")
    labels = used.index
    used = used.reset_index(drop=True)
    require_finite(used, named, function="sp.bayes_gam")
    lhs = formula.split("~", 1)[0].strip()
    y_df, _ = create_design_matrices(f"{lhs} ~ 1", used)
    y = np.asarray(y_df, dtype=float).reshape(len(y_df), -1)[:, -1]
    with warnings.catch_warnings():
        # only the bases and the parsed design are used from this fit, not
        # its tests of the smooths
        warnings.simplefilter("ignore", IntegrationWarning)
        base = gam(formula, used, family="gaussian", k=k, lambda_=1.0)
    A = base._design(used)
    n = len(y)
    if len(A) != n:
        raise DataInsufficient("sp.bayes_gam: a transformed variable is missing.")

    def column(name: Optional[str]) -> Optional[np.ndarray]:
        return None if name is None else np.asarray(used[name], dtype=float)

    s_y = float(np.std(y, ddof=1)) if fam == "gaussian" else 1.0
    if float(np.ptp(y)) == 0.0:
        raise DataInsufficient("sp.bayes_gam: the outcome does not vary.")

    def in_units(spec: Any) -> Any:
        """A prior on ``sd / s_y`` restated for ``sd``."""
        spec = tuple(spec)
        if len(spec) < 2 or s_y == 1.0:
            return spec
        a = float(spec[1])
        if spec[0] == "exponential":
            return (spec[0], a / s_y)
        if spec[0] == "gamma" and len(spec) == 3:
            return (spec[0], a, float(spec[2]) * s_y**2)
        return (spec[0], a * s_y, *spec[2:])

    if family_prior is None:
        fp: Any = ("exponential", 1.0 / s_y) if fam == "gaussian" else None
    else:
        fp = in_units(family_prior) if fam == "gaussian" else tuple(family_prior)
    lik = make_likelihood(
        fam, y, np.ones(n), column(trials), column(exposure), None, fp, "bayes_gam", lhs
    )
    if fam == "gaussian":
        lik.hypers[0].name = "sigma"
        lik.hypers[0].natural = lambda t: np.exp(-0.5 * np.asarray(t, dtype=float))
    par = list(base._par_names)
    kp = len(par)
    sd_x = A[:, :kp].std(axis=0, ddof=1)
    prec = np.array(
        [
            0.0 if nm == "Intercept" else (s / (prior_scale * s_y)) ** 2
            for nm, s in zip(par, sd_x)
        ]
    )
    sprior = in_units(smooth_prior)
    blocks: List[Tuple[Effect, Any]] = []
    for sm in base._smooths:
        Z = A[:, sm.cols]
        eff = _smooth_effect(sm, Z, sprior, prior_scale * s_y)
        blocks.append((eff, sparse.csr_matrix(Z) if sm.kind == "re" else Z))
    off = column(offset)
    model = LatentGaussian(
        lik, A[:, :kp], par, blocks, offset=off, prior_mean=0.0, prior_prec=prec
    )
    hnames = [h.name for h in model.hypers]
    front = [h for h in hnames if h.startswith("sd:")]
    names = par + front + [h for h in hnames if h not in front]
    order = [hnames.index(h) for h in names[kp:]]
    parts = {
        "y": y,
        "A": A,
        "offset": model.offset,
        "family": fam,
        "trials": column(trials),
        "exposure": column(exposure),
        "prior": [h.prior_text for h in model.hypers] + [prior_scale],
    }
    thetas, fields, rate = run_field(
        ctl,
        model,
        parts,
        draws=draws,
        burnin=burnin,
        thin=thin,
        chains=chains,
        seed=seed,
        default_burnin=1000,
    )

    def report(theta: np.ndarray, x: np.ndarray) -> np.ndarray:
        nat = model.natural(theta)[:, order] if model.d else np.zeros((len(x), 0))
        return np.column_stack([x[:, :kp], nat])

    ctl.map_rows(lambda b: report(b[:, : model.d], b[:, model.d :]))
    prev = ctl.prev
    lab = None if prev is None else prev.chain
    field_all = ctl.stack(fields, None if prev is None else prev._field, lab)
    theta_all = ctl.stack(thetas, None if prev is None else prev._theta, lab)
    prior = {h.name: h.prior_text for h in model.hypers}
    prior["coefficients"] = f"N(0, ({prior_scale:g} * {s_y:.4g} / sd(x))^2)"
    prior["constant"] = "flat"
    res = assemble(
        BayesGAMResult,
        ctl,
        [report(t, x) for t, x in zip(thetas, fields)],
        names,
        level=level,
        burnin=burnin,
        info={"family": fam, "k": k, "latent_size": model.p},
        model="gam",
        formula=formula,
        n_obs=n,
        sampler="one-block Metropolis-Hastings with elliptical slice moves",
        acceptance_rate=ctl.rate(rate, None if prev is None else prev.acceptance_rate),
        prior=prior,
    )
    res._field, res._theta = field_all, theta_all
    res._parts = _Parts(base, lik, A, model.offset, offset, labels)
    res.smooth_terms = _terms_table(model, base._smooths, res, field_all, theta_all)
    return res  # type: ignore[no-any-return]


def _terms_table(
    model: LatentGaussian, smooths: Any, res: Any, x: np.ndarray, theta: np.ndarray
) -> pd.DataFrame:
    """Posterior of each smooth's standard deviation and effective degrees
    of freedom (over at most 200 draws)."""
    pick = np.unique(np.linspace(0, len(x) - 1, min(200, len(x))).astype(int))
    edf = np.zeros((len(pick), len(smooths)))
    for r, i in enumerate(pick):
        th = theta[i]
        W = -model.lik.derivs(model.offset + model.A @ x[i], th)[1]
        Q = model.precision(th)
        G = (
            (model.At.multiply(W) @ model.A).toarray()
            if sparse.issparse(model.A)
            else (model.A * W[:, None]).T @ model.A
        )
        H = np.asarray(Q.toarray() if sparse.issparse(Q) else Q) + G
        F = linalg.solve(H, G, assume_a="pos")
        edf[r] = [np.trace(F[e.cols, e.cols]) for e in model.effects]
    rows = []
    for j, sm in enumerate(smooths):
        own = [c for c in res.table.index if c.startswith(f"sd:{sm.label}")]
        own = [c for c in own if c == f"sd:{sm.label}" or sm.kind == "te"]
        t = res.table.loc[own[0]]
        rows.append(
            {
                "term": sm.label,
                "k": sm.k,
                "edf": float(edf[:, j].mean()),
                "sd": float(t["mean"]),
                "lower": float(t["lower"]),
                "upper": float(t["upper"]),
            }
        )
    return pd.DataFrame(rows)


__all__ = ["bayes_gam", "BayesGAMResult"]
