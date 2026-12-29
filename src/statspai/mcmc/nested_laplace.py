"""Deterministic approximate Bayes for latent Gaussian models: ``sp.inla``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._input_validation import check_columns, offset_rule, require_finite, weight_rule
from .._result_serialize import ResultProtocolMixin
from .._result_tidy import check_stored_level
from ..core._collinear import drop_collinear
from ..core.utils import create_design_matrices
from ..exceptions import DataInsufficient, MethodIncompatibility
from ..output._lineage import records_provenance
from ._core import refuse_idle
from ._lgm import (
    BinomialLik,
    GaussianLik,
    LatentGaussian,
    Likelihood,
    NegBinLik,
    PoissonLik,
)
from ._lgm_effects import DEFAULT_PRIOR, build_effect, effect_columns
from ._nested_laplace import (
    Explorer,
    HyperGrid,
    LatentFit,
    hyper_sample,
    latent_marginals,
    weighted_summary,
)

_COLS = ["mean", "sd", "lower", "median", "upper"]
_FAMILIES = ("gaussian", "binomial", "poisson", "nbinomial")


@dataclass
class INLAResult(ResultProtocolMixin):
    """Posterior marginals computed by :func:`inla`.

    Attributes
    ----------
    params, std_errors : pd.Series
        Posterior means and standard deviations of the fixed effects.
    table : pd.DataFrame
        Fixed effects: mean, sd, equal-tailed interval and median.
    hyper : pd.DataFrame
        The same for the hyperparameters on their natural scale; every
        precision is followed by the standard deviation it implies.
    effects : dict
        One table per entry of ``effects=``, a row per level.
    fitted : pd.DataFrame
        One row per row used: the linear predictor (``mean``, ``sd``,
        ``lower``, ``upper``) and ``response``, the posterior mean of the
        probability or rate. Rows with a missing outcome are predictions.
    log_marginal_likelihood : float
        Laplace approximation of the log of ``p(y)``. With a flat prior on
        the constant it is defined up to an additive constant, so compare
        it only between models with the same fixed effects.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> g = np.repeat(np.arange(12), 5)
    >>> y = rng.poisson(np.exp(1 + 0.5 * rng.normal(size=12)[g]))
    >>> fit = sp.inla("y ~ 1", pd.DataFrame({"y": y, "g": g}),
    ...               effects={"g": "iid"}, family="poisson")
    >>> isinstance(fit, sp.INLAResult)
    True
    >>> list(fit.hyper.index)
    ['precision:g', 'sd:g']
    """

    formula: str
    family: str
    params: pd.Series
    std_errors: pd.Series
    table: pd.DataFrame
    hyper: pd.DataFrame
    effects: Dict[str, pd.DataFrame]
    fitted: pd.DataFrame
    log_marginal_likelihood: float
    n_obs: int
    alpha: float
    prior: Dict[str, Any]
    model_info: Dict[str, Any]
    _fit: Optional[LatentFit] = field(default=None, repr=False)
    _grid: Optional[HyperGrid] = field(default=None, repr=False)
    _index: Dict[str, int] = field(default_factory=dict, repr=False)

    _citation_keys = ("rue2009approximate",)

    @property
    def method(self) -> str:
        return "Integrated nested Laplace approximation"

    def conf_int(self) -> pd.DataFrame:
        """Equal-tailed credible intervals of the fixed effects."""
        return self.table[["lower", "upper"]].copy()

    def marginal(self, term: str) -> pd.DataFrame:
        """Posterior density of a fixed effect (its name) or of one level of
        an effect (``'<effect>[<level>]'``) on a grid."""
        if self._fit is None or term not in self._index:
            raise MethodIncompatibility(
                f"marginal: {term!r} is not a fixed effect or an effect level.",
                recovery_hint="Names are in result.params and, for levels, "
                "'<effect>[<level>]'.",
            )
        j = self._index[term]
        m = self._fit.marginals
        return pd.DataFrame({"x": m.x[j], "density": m.density[j]})

    def summary(self) -> str:
        pct = f"{100 * (1 - self.alpha):g}%"
        ren = {"lower": f"[{pct}", "upper": "interval]"}
        info = self.model_info
        lines = [
            f"Integrated nested Laplace approximation    {self.formula}",
            f"Family: {self.family}    Observations: {self.n_obs}    "
            f"Latent variables: {info['latent_size']}",
            f"Strategy: {info['strategy']}    Integration: {info['integration']} "
            f"({info['integration_points']} points)",
            "",
            "Fixed effects",
            self.table.rename(columns=ren).to_string(float_format="{:.5g}".format),
        ]
        if len(self.hyper):
            lines += [
                "",
                "Hyperparameters",
                self.hyper.rename(columns=ren).to_string(float_format="{:.5g}".format),
            ]
        for k, t in self.effects.items():
            lines.append("")
            lines.append(
                f"Effect {k}: {info['effects'][k]}, {len(t)} levels; posterior "
                f"means from {t['mean'].min():.4g} to {t['mean'].max():.4g}"
            )
        lines += ["", f"Log marginal likelihood: {self.log_marginal_likelihood:.4f}"]
        return "\n".join(lines)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return self.summary()

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        check_stored_level(conf_level, 1 - self.alpha)
        out = self.table.reset_index().rename(
            columns={"index": "term", "mean": "estimate", "sd": "std_error"}
        )
        return out


def count_outcome(y: np.ndarray, who: str, dep: str) -> None:
    if np.any(y < 0) or np.any(np.abs(y - np.round(y)) > 1e-8):
        raise MethodIncompatibility(
            f"sp.{who}: the outcome {dep} must hold counts (0, 1, 2, ...).",
            recovery_hint="Use exposure= for a rate, with the counts as outcome.",
        )


def check_family_options(
    who: str, family: str, trials: Any, exposure: Any, family_prior: Any
) -> None:
    """Refuse the options of another outcome family (``inla``, ``bayes_gam``)."""
    count = family in ("poisson", "nbinomial")
    refuse_idle(
        who,
        {
            "trials": (
                trials is not None and family != "binomial",
                "family='binomial'",
            ),
            "exposure": (exposure is not None and not count, "family='poisson'"),
            "family_prior": (
                family_prior is not None and family not in ("gaussian", "nbinomial"),
                "family='gaussian' or 'nbinomial'",
            ),
        },
    )


def make_likelihood(
    family: str,
    y: np.ndarray,
    use: np.ndarray,
    trials: Optional[np.ndarray],
    exposure: Optional[np.ndarray],
    weights: Optional[np.ndarray],
    prior: Any,
    who: str,
    dep: str,
) -> Likelihood:
    """The outcome model shared by ``sp.inla`` and ``sp.bayes_gam``."""
    live = use > 0
    seen = y[live]
    if family == "gaussian":
        if weights is not None and np.any(~(weights[live] > 0)):
            raise MethodIncompatibility(f"sp.{who}: weights must be positive.")
        if float(np.ptp(seen)) == 0.0:
            raise DataInsufficient(f"sp.{who}: the outcome {dep} does not vary.")
        return GaussianLik(y, use, prior or DEFAULT_PRIOR, weights)
    if weights is not None:
        raise MethodIncompatibility(
            f"sp.{who}: weights= scales the precision of a gaussian outcome; it "
            f"is not available for family='{family}'."
        )
    count_outcome(seen, who, dep)
    if family == "binomial":
        n = np.ones(y.size) if trials is None else trials
        if np.any(n[live] < 1) or np.any(seen > n[live]):
            raise MethodIncompatibility(
                f"sp.{who}: a binomial outcome must lie between 0 and the "
                "number of trials"
                + (" (1 without trials=)." if trials is None else "."),
                recovery_hint="Pass trials= for grouped data.",
            )
        return BinomialLik(y, n, use)
    e = np.ones(y.size) if exposure is None else exposure
    if np.any(~(e > 0)):
        raise MethodIncompatibility(f"sp.{who}: exposure must be positive.")
    if family == "poisson":
        return PoissonLik(y, e, use)
    return NegBinLik(y, e, use, prior or ("gamma", 1.0, 0.1))


def hyper_table(
    model: LatentGaussian, grid: HyperGrid, alpha: float
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Natural-scale table and the prior statements."""
    probs = [alpha / 2, 0.5, 1 - alpha / 2]
    th, w = hyper_sample(grid)
    rows, names = [], []
    for j, h in enumerate(model.hypers):
        vals = np.asarray(h.natural(th[:, j]))
        pairs = [(h.name, vals)]
        if h.name.startswith("precision"):
            pairs.append(("sd" + h.name[len("precision") :], vals**-0.5))
        for nm, v in pairs:
            m, s, q = weighted_summary(v, w, probs)
            rows.append([m, s, q[0], q[1], q[2]])
            names.append("sd:residual" if nm == "sd" else nm)
    return (
        pd.DataFrame(rows, index=names, columns=_COLS, dtype=float),
        pd.DataFrame({h.name: [h.prior_text] for h in model.hypers}),
    )


@offset_rule("inla", drop=False)
@records_provenance("sp.inla")
@weight_rule("inla")
def inla(
    formula: str,
    data: pd.DataFrame,
    effects: Optional[Mapping[str, Any]] = None,
    family: Literal["gaussian", "binomial", "poisson", "nbinomial"] = "gaussian",
    trials: Optional[str] = None,
    exposure: Optional[str] = None,
    offset: Optional[str] = None,
    weights: Optional[str] = None,
    prior_mean: float = 0.0,
    prior_var: float = 1000.0,
    intercept_prior_var: Optional[float] = None,
    family_prior: Optional[Sequence[Any]] = None,
    strategy: Literal["gaussian", "simplified", "laplace"] = "simplified",
    integration: Literal["auto", "grid", "ccd", "eb"] = "auto",
    step: Optional[float] = None,
    laplace_effects: bool = False,
    alpha: float = 0.05,
    cutoff: float = 7.5,
) -> INLAResult:
    """Integrated nested Laplace approximation for latent Gaussian models.

    Posterior marginals of a generalised linear model with structured
    Gaussian effects (exchangeable groups, random walks, autoregressions,
    areas on a map) without simulation. The posterior of the variance
    parameters is found by a Laplace approximation and explored on a grid;
    the marginal of each coefficient is a mixture over that grid. The
    counterpart of ``inla()`` in R-INLA (which is not on CRAN).

    Parameters
    ----------
    formula : str
        ``"y ~ x1 + x2"``: the fixed effects. Rows whose outcome is missing
        stay in and are predicted (``result.fitted``).
    data : DataFrame
    effects : dict, optional
        The latent Gaussian effects, ``{column: model}`` or
        ``{label: {"model": ..., "column": ..., ...}}``. Models:

        - ``"iid"``: exchangeable levels;
        - ``"rw1"``, ``"rw2"``: first- and second-order random walks over an
          equally spaced column;
        - ``"ar1"``: stationary first-order autoregression, with hyperparameters
          the marginal precision and ``rho``;
        - ``"besag"``: intrinsic conditional autoregression over ``graph=``;
        - ``"leroux"``: precision ``tau ((1 - lambda) I + lambda R)`` over
          ``graph=``, from exchangeable to intrinsic;
        - ``"generic"``: ``tau`` times the matrix ``precision=`` (a labelled
          DataFrame; ``rank_deficiency=`` if it is singular).

        Options of an entry: ``column`` (default: the label), ``prior`` of
        the standard deviation or precision, ``weight`` (a column that
        multiplies the effect, for a random slope), ``graph``, ``scale``
        (scale the structure matrix so that the typical marginal variance
        is one; R-INLA ``scale.model``) and ``constraint`` (``"sum"``, the
        default for intrinsic models; ``"trend"`` also removes the linear
        trend; ``None``). An intrinsic model on a map has one zero-sum
        constraint per connected component.
    family : {'gaussian', 'binomial', 'poisson', 'nbinomial'}
        With identity, logit and log links.
    trials : str, optional
        Column with the number of trials of a binomial outcome.
    exposure : str, optional
        Positive column multiplying the rate of a count model (R-INLA
        ``E=``).
    offset : str, optional
        Column added to the linear predictor.
    weights : str, optional
        Column multiplying the precision of a gaussian outcome (R-INLA
        ``scale=``).
    prior_mean, prior_var : float
        Normal prior of the fixed effects other than the constant. The
        defaults, 0 and 1000, are those of R-INLA; they are vague only for
        regressors of ordinary scale.
    intercept_prior_var : float, optional
        Prior variance of the constant; flat by default, as in R-INLA.
    family_prior : tuple, optional
        Prior of the gaussian residual precision, default
        ``("gamma", 1, 5e-5)``, or of the negative binomial size, default
        ``("gamma", 1, 0.1)`` (R-INLA uses another prior for the size).
        Same syntax as ``prior`` in ``effects``: ``("pc", u, a)`` for
        ``P(sd > u) = a``, ``("gamma", shape, rate)`` on the precision,
        ``("half_cauchy", scale)`` or ``("half_normal", scale)`` on the
        standard deviation. The default of every effect is
        ``("gamma", 1, 5e-5)``, R-INLA's, which puts most of its mass on
        very small standard deviations; ``("pc", 1, 0.01)`` is the usual
        recommendation.
    strategy : {'simplified', 'gaussian', 'laplace'}
        Approximation of the marginals given the hyperparameters.
        ``'gaussian'`` uses the Gaussian approximation as it is.
        ``'simplified'`` corrects its mean and skewness to first order;
        its means are close to those of ``'laplace'``. ``'laplace'``
        recomputes a Laplace approximation along a grid for each fixed
        effect, and for every latent variable with
        ``laplace_effects=True``.
    integration : {'auto', 'grid', 'ccd', 'eb'}
        Points for the hyperparameters: a full grid (``'auto'`` up to
        three of them), a central composite design (four to eight) or the
        mode only (empirical Bayes). The design has few points: under a skewed
        posterior of the variances its group means can be off by about 0.2
        posterior standard deviations (``'grid'`` takes up to four).
    step : float, optional
        Spacing of the grid in posterior standard deviations; by default
        0.5, 0.75 and 1 for one, two and three hyperparameters.
    laplace_effects : bool
        See ``strategy``. Costs one matrix factorisation per latent
        variable, grid value and hyperparameter point.
    alpha : float
        One minus the mass of the credible intervals.
    cutoff : float, default 7.5
        The grid leaves out points whose log posterior is this much below
        the mode (``diff.logdens`` in R-INLA). The default loses about
        ``5e-4`` of the mass; ``cutoff=25`` with ``step=0.25`` integrates to
        about ``1e-6``, at the price of many more points.

    Returns
    -------
    INLAResult

    Notes
    -----
    The approximation is exact for a gaussian outcome apart from the
    integration over the hyperparameters. It is weakest for binary
    outcomes with very few observations per latent variable, where the
    posterior of a variance is the part to distrust; ``sp.bayes_mixed``,
    ``sp.bayes_gam`` and ``sp.bayes_apc`` sample the same posteriors.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> t = np.arange(60)
    >>> x = rng.normal(size=60)
    >>> y = rng.poisson(np.exp(1 + 0.3 * x + np.sin(t / 10)))
    >>> d = pd.DataFrame({"y": y, "x": x, "t": t})
    >>> fit = sp.inla("y ~ x", d, effects={"t": "rw2"}, family="poisson")
    >>> bool(abs(fit.params["x"] - 0.3) < 3 * fit.std_errors["x"])
    True
    >>> len(fit.effects["t"])
    60

    References
    ----------
    [@rue2009approximate; @simpson2017penalising; @sorbye2014scaling]
    """
    who = "inla"
    fam = {"normal": "gaussian", "negbin": "nbinomial", "logit": "binomial"}.get(
        str(family), str(family)
    )
    if fam not in _FAMILIES:
        raise MethodIncompatibility(
            f"sp.inla: family must be one of {list(_FAMILIES)}; got {family!r}.",
            recovery_hint=f"Choose a family from {list(_FAMILIES)}.",
        )
    if strategy not in ("gaussian", "simplified", "laplace"):
        raise MethodIncompatibility(
            "sp.inla: strategy must be 'gaussian', 'simplified' or 'laplace'; "
            f"got {strategy!r}."
        )
    if not np.isfinite(cutoff) or cutoff < 2:
        raise MethodIncompatibility(
            f"sp.inla: cutoff must be at least 2; got {cutoff!r}.",
            recovery_hint="It is a difference of log densities; the default is 7.5.",
        )
    if integration not in ("auto", "grid", "ccd", "eb"):
        raise MethodIncompatibility(
            "sp.inla: integration must be 'auto', 'grid', 'ccd' or 'eb'; got "
            f"{integration!r}."
        )
    if not 0.0 < alpha < 1.0:
        raise MethodIncompatibility(f"sp.inla: alpha must be in (0, 1); got {alpha}.")
    if not prior_var > 0 or not (
        intercept_prior_var is None or intercept_prior_var > 0
    ):
        raise MethodIncompatibility("sp.inla: prior variances must be positive.")
    if effects is not None and not isinstance(effects, Mapping):
        raise MethodIncompatibility(
            "sp.inla: effects must be a dict such as {'region': 'iid'}.",
            recovery_hint="{'time': {'model': 'rw2', 'prior': ('pc', 1, 0.01)}}",
        )
    check_family_options("inla", fam, trials, exposure, family_prior)
    used = effect_columns(effects)
    extra = {"trials": trials, "exposure": exposure, "offset": offset}
    extra["weights"] = weights
    check_columns(
        data,
        {
            **{k: v for k, v in extra.items() if v},
            **{f"effects[{k}]": v for k, v in used.items()},
        },
        function="sp.inla",
    )
    if "~" not in formula:
        raise MethodIncompatibility("sp.inla: formula must look like 'y ~ x1 + x2'.")
    frame = data.reset_index(drop=True)
    lhs, rhs = formula.split("~", 1)
    side = sorted(
        {c for v in used.values() for c in v} | {v for v in extra.values() if v}
    )
    work = frame.loc[frame[side].notna().all(axis=1)] if side else frame
    work = work.assign(_sp_one_=1.0)
    _, X_df = create_design_matrices(f"_sp_one_ ~ {rhs}", work)
    work = work.loc[X_df.index]
    y_df, _ = create_design_matrices(f"{lhs.strip()} ~ 1", work)
    dep = str(y_df.columns[-1]) if hasattr(y_df, "columns") else lhs.strip()
    y_s = pd.Series(
        np.asarray(y_df, dtype=float).reshape(len(y_df), -1)[:, -1], y_df.index
    )
    y = y_s.reindex(work.index).to_numpy(dtype=float)
    use = np.isfinite(y).astype(float)
    y = np.where(use > 0, y, 0.0)
    n_obs = int(use.sum())
    X, xnames, omitted, _ = drop_collinear(
        np.asarray(X_df, dtype=float),
        [str(c) for c in X_df.columns],
        "inla",
        formula=formula,
        design_info=getattr(X_df, "design_info", None),
    )
    if n_obs <= X.shape[1]:
        raise DataInsufficient(
            f"sp.inla: {n_obs} observed outcomes for {X.shape[1]} fixed effects."
        )

    def column(name: Optional[str]) -> Optional[np.ndarray]:
        if name is None:
            return None
        require_finite(work, [name], function="sp.inla")
        return np.asarray(work[name], dtype=float)

    lik = make_likelihood(
        fam,
        y,
        use,
        column(trials),
        column(exposure),
        column(weights),
        family_prior,
        who,
        dep,
    )
    blocks = [build_effect(str(k), v, work) for k, v in (effects or {}).items()]
    prec = np.full(len(xnames), 1.0 / prior_var)
    for j, nm in enumerate(xnames):
        if nm == "Intercept":
            prec[j] = 0.0 if intercept_prior_var is None else 1.0 / intercept_prior_var
    model = LatentGaussian(
        lik,
        X,
        xnames,
        blocks,
        offset=column(offset),
        prior_mean=np.where(np.array(xnames) == "Intercept", 0.0, prior_mean),
        prior_prec=prec,
    )
    if model.d > 8:
        raise MethodIncompatibility(
            f"sp.inla: {model.d} hyperparameters; the exploration is meant for a "
            "handful (at most 8)."
        )
    how = integration
    if how == "auto":
        how = "grid" if model.d <= 3 else "ccd"
    if how == "grid" and model.d > 4:
        raise MethodIncompatibility(
            f"sp.inla: a full grid over {model.d} hyperparameters is too large.",
            recovery_hint="Use integration='ccd'.",
        )
    ex = Explorer(model)
    grid = ex.explore(how, step, float(cutoff))
    idx = np.arange(model.p if laplace_effects else model.k)
    fit = latent_marginals(ex, grid, strategy, idx)
    probs = [alpha / 2, 0.5, 1 - alpha / 2]
    q = fit.marginals.quantiles(probs)
    full = pd.DataFrame(
        {
            "mean": fit.marginals.mean,
            "sd": fit.marginals.sd,
            "lower": q[:, 0],
            "median": q[:, 1],
            "upper": q[:, 2],
        }
    )
    table = full.iloc[: model.k].set_axis(xnames, axis=0)
    out_effects, index = {}, {nm: j for j, nm in enumerate(xnames)}
    for e in model.effects:
        t = full.iloc[e.cols].reset_index(drop=True)
        t.insert(0, "level", e.levels)
        out_effects[e.label] = t
        index.update(
            {f"{e.label}[{lv}]": e.cols.start + i for i, lv in enumerate(e.levels)}
        )
    hyper, stated = hyper_table(model, grid, alpha)
    w = grid.weights
    eta = w @ fit.eta_mean
    eta_sd = np.sqrt(w @ (fit.eta_var + (fit.eta_mean - eta) ** 2))
    gh_x, gh_w = np.polynomial.hermite_e.hermegauss(21)
    gh_w = gh_w / gh_w.sum()
    resp = np.zeros(model.n)
    for k in range(len(w)):
        for z, v in zip(gh_x, gh_w):
            resp += w[k] * v * lik.mean(fit.eta_mean[k] + z * np.sqrt(fit.eta_var[k]))
    from scipy.special import ndtri

    half = ndtri(1 - alpha / 2) * eta_sd
    fitted = pd.DataFrame(
        {
            "mean": eta,
            "sd": eta_sd,
            "lower": eta - half,
            "upper": eta + half,
            "response": resp,
            "observed": use > 0,
        },
        index=data.index[work.index.to_numpy()],
    )
    prior: Dict[str, Any] = {
        "fixed effects": f"N({prior_mean:g}, {prior_var:g})",
        "constant": (
            "flat" if intercept_prior_var is None else f"N(0, {intercept_prior_var:g})"
        ),
    }
    prior.update({k: str(v.iloc[0]) for k, v in stated.items()})
    info: Dict[str, Any] = {
        "strategy": "exact" if fam == "gaussian" else strategy,
        "integration": grid.strategy if model.d else "none",
        "integration_points": len(grid.points),
        "latent_size": model.p,
        "effects": {e.label: e.model for e in model.effects},
        "link": {"gaussian": "identity", "binomial": "logit"}.get(fam, "log"),
        "n_predicted": int((use == 0).sum()),
        "hyper_mode": {
            h.name: float(h.natural(np.array([t]))[0])
            for h, t in zip(model.hypers, grid.mode)
        },
    }
    if omitted:
        info["omitted"] = omitted
    notes: List[str] = []
    ess = float(1.0 / (w**2).sum())
    info["integration_effective_points"] = ess
    info["warnings"] = notes
    return INLAResult(
        formula=formula,
        family=fam,
        params=table["mean"].copy(),
        std_errors=table["sd"].copy(),
        table=table,
        hyper=hyper,
        effects=out_effects,
        fitted=fitted,
        log_marginal_likelihood=grid.log_marginal,
        n_obs=n_obs,
        alpha=float(alpha),
        prior=prior,
        model_info=info,
        _fit=fit,
        _grid=grid,
        _index=index,
    )


__all__ = ["inla", "INLAResult"]
