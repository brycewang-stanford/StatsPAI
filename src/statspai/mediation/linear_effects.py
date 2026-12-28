"""Linear-model mediation effects with several mediators (``sp.mediate_linear``).

The linear-model estimators of Wodtke and Zhou's *Causal Mediation Analysis*
(Stata ``cmed linear``, R ``cmedR``):

* natural effects of a set of mediators taken together;
* path-specific effects of causally ordered mediators, from nested fits;
* controlled direct effects;
* interventional effects and controlled direct effects when a mediator-outcome
  confounder is itself affected by the treatment, by regression with residuals
  ([@wodtke2020effect]): the confounder enters the outcome model as its
  residual from a regression on treatment and covariates, so its own
  treatment effect stays in the treatment coefficient.

With covariates centred at their means, every effect is a function of the
regression coefficients and, when both the treatment and the mediator
interact with covariates, of second moments of the covariates. All of these
solve one system of estimating equations, whose sandwich gives the standard
errors (:func:`._med_core.stacked_influence`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union, cast

import numpy as np
import pandas as pd

from .._input_validation import weight_rule
from ..core._covariates import expands_categorical_covariates as _expands_categorical
from ..core.results import CausalResult
from ..exceptions import DataInsufficient, MethodIncompatibility
from . import _med_core as mc

__all__ = ["mediate_linear"]

_FN = "mediate_linear"


@dataclass
class _Spec:
    effect: str
    interaction: bool
    cxd: List[int]
    cxm: List[int]
    lxm: List[int]
    l_links: List[str]
    levels: Tuple[float, float]
    at: str
    m: np.ndarray


class _System:
    """Designs, fits and estimating equations of one call."""

    def __init__(self, md: mc.MedData, spec: _Spec) -> None:
        self.md, self.s = md, spec
        K = len(md.blocks)
        self.upto = list(range(1, K + 1)) if spec.effect == "paths" else [K]
        self.kz = 2 + md.C.shape[1] + len(spec.cxd)

    # -- designs -------------------------------------------------------
    def z(self, d: Any, C: np.ndarray) -> np.ndarray:
        d = np.broadcast_to(d, (self.md.n,))
        return np.column_stack(
            [np.ones(self.md.n), d, C, d[:, None] * C[:, self.s.cxd]]
        )

    def w(self, M: np.ndarray, C: np.ndarray, R: np.ndarray) -> np.ndarray:
        d = self.md.d
        cols = [np.ones(self.md.n), d, M]
        if self.s.interaction:
            cols.append(d[:, None] * M)
        cols += [C, d[:, None] * C[:, self.s.cxd], mc.products(M, C[:, self.s.cxm])]
        cols += [R, mc.products(M, R[:, self.s.lxm])]
        return np.column_stack(cols)

    def residuals(self, delta: np.ndarray, C: np.ndarray) -> np.ndarray:
        """``L`` minus its fitted mean given treatment and covariates."""
        eta = self.z(self.md.d, C) @ delta
        cols = [
            self.md.L[:, j] - (mc.expit(eta[:, j]) if link == "logit" else eta[:, j])
            for j, link in enumerate(self.s.l_links)
        ]
        return np.column_stack(cols) if cols else np.zeros((self.md.n, 0))

    # -- fits ----------------------------------------------------------
    def fit(self) -> Dict[str, Any]:
        md, s = self.md, self.s
        mu = np.average(md.C, axis=0, weights=md.w) if md.C.shape[1] else np.zeros(0)
        C = md.C - mu
        Z = self.z(md.d, C)
        mc.check_rank(Z, "mediator model", _FN)
        beta = mc.wls(Z, md.M, md.w)
        delta = np.column_stack(
            [
                (
                    mc.logit_fit(Z, md.L[:, j], md.w)
                    if link == "logit"
                    else mc.wls(Z, md.L[:, j], md.w)
                )
                for j, link in enumerate(s.l_links)
            ]
            or [np.zeros((self.kz, 0))]
        )
        R = self.residuals(delta, C)
        gammas = []
        for j in self.upto:
            W = self.w(md.mediators(j), C, R)
            if md.n <= W.shape[1] + 1:
                raise DataInsufficient(
                    f"{_FN}: {md.n} rows for an outcome model with "
                    f"{W.shape[1]} terms.",
                    recovery_hint="Use fewer covariates, mediators or interactions.",
                )
            mc.check_rank(W, "outcome model", _FN)
            gammas.append(mc.wls(W, md.y, md.w))
        return {"mu": mu, "delta": delta, "beta": beta, "gammas": gammas}

    # -- effects -------------------------------------------------------
    def split(self, g: np.ndarray, q: int) -> Dict[str, np.ndarray]:
        """Outcome coefficients by role for a fit with ``q`` mediators."""
        s, out, pos = self.s, {}, 2
        sizes = [
            ("m", q),
            ("dm", q if s.interaction else 0),
            ("c", self.md.C.shape[1]),
            ("dc", len(s.cxd)),
            ("mc", q * len(s.cxm)),
        ]
        out["0"], out["d"] = g[0], g[1]
        for name, size in sizes:
            out[name] = g[pos : pos + size]
            pos += size
        return out

    def units(self, par: Dict[str, Any]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Per-row numerators and denominators of every reported effect.

        The effect is ``mean(num) / mean(den)``; the denominator is one
        except for the proportion mediated.
        """
        s, md = self.s, self.md
        a0, a1 = s.levels
        C = md.C - par["mu"]
        if s.at == "means":
            C = np.zeros_like(C)
        one = np.ones(md.n)

        def mean(g: np.ndarray, j: int, a: float, am: float) -> np.ndarray:
            cols = [c for b in md.blocks[:j] for c in b]
            q = len(cols)
            p = self.split(g, q)
            slope = p["m"] + (a * p["dm"] if s.interaction else 0.0)
            slope = np.broadcast_to(slope, (md.n, q))
            if s.cxm:
                slope = slope + C[:, s.cxm] @ p["mc"].reshape(q, -1).T
            base = p["0"] + p["d"] * a + C @ p["c"] + a * (C[:, s.cxd] @ p["dc"])
            med = self.z(am, C) @ par["beta"][:, cols]
            out: np.ndarray = base + (slope * med).sum(axis=1)
            return out

        if s.effect == "cde":
            p = self.split(par["gammas"][0], md.M.shape[1])
            per = p["d"] + (p["dm"] @ s.m if s.interaction else 0.0)
            num = (a1 - a0) * (per + C[:, s.cxd] @ p["dc"])
            return [np.broadcast_to(num, (md.n,))], [one]
        if s.effect == "paths":
            nde, nie = [], one
            for j, g in zip(self.upto, par["gammas"]):
                y10 = mean(g, j, a1, a0)
                nde.append(y10 - mean(g, j, a0, a0))
                if j == 1:
                    nie = mean(g, j, a1, a1) - y10
            eff = mc.paths_from_natural(nde, nie)
            return eff, [one] * len(eff)
        g, j = par["gammas"][0], len(md.blocks)
        y11, y10 = mean(g, j, a1, a1), mean(g, j, a1, a0)
        y01, y00 = mean(g, j, a0, a1), mean(g, j, a0, a0)
        eff = [y11 - y10, y10 - y00]
        if s.effect == "natural":
            if s.interaction:
                eff += [y01 - y00, y11 - y01]
            return eff + [y11 - y00, y11 - y10], [one] * (len(eff) + 1) + [y11 - y00]
        return eff + [y11 - y00], [one] * 3

    def names(self) -> List[str]:
        s = self.s
        if s.effect == "cde":
            return ["CDE"]
        if s.effect == "paths":
            return mc.path_names(len(self.md.blocks))
        if s.effect == "interventional":
            return ["IIE", "IDE", "OE"]
        extra = ["PNIE", "TNDE"] if s.interaction else []
        return ["NIE", "NDE"] + extra + ["TE", "Prop. Mediated"]

    def values(self, par: Dict[str, Any]) -> np.ndarray:
        num, den = self.units(par)
        w = self.md.w
        out = []
        for a, b in zip(num, den):
            bottom = mc.wmean(b, w)
            out.append(mc.wmean(a, w) / bottom if bottom != 0 else np.nan)
        return np.array(out)

    # -- estimating equations ------------------------------------------
    def pack(self, par: Dict[str, Any], eff: np.ndarray) -> np.ndarray:
        parts = [par["mu"], par["delta"].ravel("F"), par["beta"].ravel("F")]
        return np.concatenate(parts + list(par["gammas"]) + [eff])

    def unpack(self, th: np.ndarray, sizes: List[int]) -> Tuple[Dict[str, Any], Any]:
        p, q, r = self.md.C.shape[1], len(self.s.l_links), self.md.M.shape[1]
        kz, pos = self.kz, 0
        mu = th[:p]
        pos = p
        delta = th[pos : pos + kz * q].reshape((kz, q), order="F")
        pos += kz * q
        beta = th[pos : pos + kz * r].reshape((kz, r), order="F")
        pos += kz * r
        gammas = []
        for k in sizes:
            gammas.append(th[pos : pos + k])
            pos += k
        return {"mu": mu, "delta": delta, "beta": beta, "gammas": gammas}, th[pos:]

    def moments(self, th: np.ndarray, sizes: List[int]) -> np.ndarray:
        md = self.md
        par, eff = self.unpack(th, sizes)
        C = md.C - par["mu"]
        Z = self.z(md.d, C)
        R = self.residuals(par["delta"], C)
        psi = [C]
        psi += [Z * R[:, [j]] for j in range(R.shape[1])]
        E = md.M - Z @ par["beta"]
        psi += [Z * E[:, [j]] for j in range(E.shape[1])]
        for j, g in zip(self.upto, par["gammas"]):
            W = self.w(md.mediators(j), C, R)
            psi.append(W * (md.y - W @ g)[:, None])
        num, den = self.units(par)
        psi.append(np.column_stack([a - e * b for a, b, e in zip(num, den, eff)]))
        out: np.ndarray = np.column_stack(psi) * md.w[:, None]
        return out

    def covariance(self, par: Dict[str, Any], eff: np.ndarray) -> Tuple[Any, Any]:
        """Covariance of the effects and their influence functions."""
        sizes = [len(g) for g in par["gammas"]]
        th = self.pack(par, eff)
        phi = mc.stacked_influence(th, lambda t: self.moments(t, sizes))
        phi_e = phi[:, -len(eff) :]
        return mc.influence_cov(phi_e, self.md.cluster), phi_e


def _links(models: Union[str, Mapping[str, str]], names: List[str]) -> List[str]:
    if isinstance(models, str):
        chosen = {c: models for c in names}
    else:
        unknown = [c for c in models if c not in names]
        if unknown:
            raise MethodIncompatibility(
                f"{_FN}: confounder_models names {unknown}, which are not in "
                "post_confounders.",
                recovery_hint="Give one model per post-treatment confounder.",
            )
        chosen = {c: models.get(c, "linear") for c in names}
    return [
        mc.check_choice(chosen[c], ("linear", "logit"), "confounder_models", _FN)
        for c in names
    ]


@_expands_categorical("covariates", "post_confounders")
@weight_rule("mediate_linear")
def mediate_linear(
    data: pd.DataFrame,
    y: str,
    treat: str,
    mediators: mc.Mediators,
    covariates: Optional[List[str]] = None,
    effect: Optional[str] = None,
    post_confounders: Optional[List[str]] = None,
    m: Union[float, Sequence[float]] = 0.0,
    interaction: bool = True,
    treat_by_covariates: mc.BoolOrList = False,
    mediator_by_covariates: mc.BoolOrList = False,
    mediator_by_confounders: mc.BoolOrList = False,
    confounder_models: Union[str, Mapping[str, str]] = "linear",
    treat_values: Tuple[float, float] = (0.0, 1.0),
    at: str = "average",
    weights: Optional[str] = None,
    cluster: Optional[str] = None,
    inference: str = "robust",
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 42,
) -> CausalResult:
    """Mediation effects from linear models, for one or several mediators.

    Stata ``cmed linear`` and R ``cmedR``'s ``linmed`` / ``linpath`` /
    ``rwrlite``: each mediator is regressed on the treatment and the
    covariates, the outcome on the treatment, the mediators and the
    covariates, and the effects are functions of the coefficients.

    Parameters
    ----------
    data : pd.DataFrame
    y : str
        Outcome.
    treat : str
        Treatment, 0/1 or continuous (see ``treat_values``).
    mediators : str or sequence
        The mediator(s). Several mediators are treated as one set, except
        under ``effect='paths'``, where they must be listed in causal order,
        first cause first, and an entry may itself be a list of columns that
        form one mediator. (Stata ``cmed`` lists them in reverse order.)
    covariates : list of str, optional
        Baseline confounders. Text columns and ``'I(x**2)'`` terms are
        expanded.
    effect : {'natural', 'paths', 'cde', 'interventional'}, optional
        - ``'natural'`` (the default): natural indirect and direct effect of
          the whole set of mediators, and the total effect.
        - ``'paths'``: the direct effect and one effect per mediator, from
          the natural direct effects of ``{M1}``, ``{M1, M2}``, ...
          (``cmed linear ..., paths``).
        - ``'cde'``: the controlled direct effect with the mediator(s) held
          at ``m``.
        - ``'interventional'`` (the default when ``post_confounders`` is
          given): interventional indirect (IIE), direct (IDE) and overall
          (OE) effects.
    post_confounders : list of str, optional
        Confounders of the mediator and the outcome that the treatment
        affects. They enter the outcome model as residuals from their own
        regression on the treatment and the covariates (regression with
        residuals). Natural and path-specific effects are not identified
        with them, so they need ``effect='interventional'`` or ``'cde'``.
    m : float or sequence of float, default 0
        Mediator value(s) of the controlled direct effect.
    interaction : bool, default True
        Treatment x mediator products in the outcome model (``cmed``'s
        default; ``False`` is ``nointeraction``).
    treat_by_covariates : bool or list of str, default False
        Treatment x covariate products in every model (``cmed``'s ``cxd``):
        all covariates, or the ones named.
    mediator_by_covariates : bool or list of str, default False
        Mediator x covariate products in the outcome model (``cxm``).
    mediator_by_confounders : bool or list of str, default False
        Mediator x residualized post-treatment confounder products in the
        outcome model (``lxm``).
    confounder_models : {'linear', 'logit'} or dict, default 'linear'
        Model used to residualize each post-treatment confounder.
        ``'logit'`` is ``cmed``'s treatment of a confounder named in
        ``cat()``.
    treat_values : (float, float), default (0, 1)
        Control and treated level of the treatment.
    at : {'average', 'means'}, default 'average'
        The effects of the sample average (``'average'``), or of a unit at
        the covariate means (``'means'``, what ``cmed`` reports). The two
        differ only for the indirect effect when both
        ``treat_by_covariates`` and ``mediator_by_covariates`` are on.
    weights : str, optional
        Sampling-weight column. Every regression and mean is weighted.
    cluster : str, optional
        Cluster column for the standard errors.
    inference : {'robust', 'bootstrap'}, default 'robust'
        ``'robust'`` is the sandwich of the stacked estimating equations
        (covariate means, confounder, mediator and outcome models, effects).
        ``'bootstrap'`` refits everything on ``n_boot`` resamples of rows or
        clusters and gives percentile intervals, as ``cmed`` does.
    n_boot : int, default 500
    alpha : float, default 0.05
    seed : int, default 42

    Returns
    -------
    CausalResult
        ``detail`` has one row per effect: ``NIE``, ``NDE``, ``PNIE``,
        ``TNDE``, ``TE`` and ``Prop. Mediated`` (natural); ``direct``,
        ``via_M2``, ``via_M1``, ..., ``total`` (paths); ``CDE``; or ``IIE``,
        ``IDE``, ``OE``. ``model_info['effects']`` is the same as a dict,
        ``model_info['vcov_effects']`` their covariance, and
        ``model_info['outcome_coef']`` / ``['mediator_coef']`` the fits.

    Notes
    -----
    Point estimates equal Stata ``cmed linear`` and R ``cmedR`` on the same
    data (``tests/reference_parity/test_mediation_cmed_parity.py``). Neither
    package has analytic standard errors.

    The path-specific effects assume that earlier mediators confound the
    later ones and that nothing else affected by the treatment does. Nested
    linear models with treatment-mediator interactions need not be mutually
    consistent; with ``interaction=False`` they are.

    References
    ----------
    [@wodtke2026causal], [@wodtke2020effect]

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 3000
    >>> x = rng.normal(size=n)
    >>> d = (x + rng.normal(size=n) > 0).astype(int)
    >>> m1 = 0.5 * d + 0.3 * x + rng.normal(size=n)
    >>> m2 = 0.4 * d + 0.6 * m1 + rng.normal(size=n)
    >>> y = 0.3 * d + 0.5 * m1 + 0.7 * m2 + 0.2 * x + rng.normal(size=n)
    >>> df = pd.DataFrame({"y": y, "d": d, "m1": m1, "m2": m2, "x": x})
    >>> r = sp.mediate_linear(df, "y", "d", ["m1", "m2"], ["x"])
    >>> r.detail["effect"].tolist()
    ['NIE', 'NDE', 'PNIE', 'TNDE', 'TE', 'Prop. Mediated']
    >>> p = sp.mediate_linear(df, "y", "d", ["m1", "m2"], ["x"],
    ...                       effect="paths", interaction=False)
    >>> p.detail["effect"].tolist()
    ['direct', 'via_M2', 'via_M1', 'total']
    """
    has_l = bool(post_confounders)
    effect = effect or ("interventional" if has_l else "natural")
    effect = mc.check_choice(
        effect, ("natural", "paths", "cde", "interventional"), "effect", _FN
    )
    at = mc.check_choice(at, ("average", "means"), "at", _FN)
    inference = mc.check_choice(inference, ("robust", "bootstrap"), "inference", _FN)
    if has_l and effect in ("natural", "paths"):
        raise MethodIncompatibility(
            f"{_FN}: {effect} effects are not identified when a mediator-outcome "
            "confounder is affected by the treatment.",
            recovery_hint="Use effect='interventional' or 'cde'.",
            alternative_functions=["sp.mediate_mr", "sp.mediate_interventional"],
        )
    md = mc.read_data(
        data,
        function=_FN,
        y=y,
        treat=treat,
        mediators=mediators,
        covariates=covariates,
        confounders=post_confounders,
        weights=weights,
        cluster=cluster,
        binary_treatment=False,
    )
    try:
        a0, a1 = (float(v) for v in treat_values)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"{_FN}: treat_values must be a pair (control, treated)."
        ) from exc
    if a0 == a1:
        raise MethodIncompatibility(f"{_FN}: the two treat_values are the same.")
    q = len(md.m_names)
    m_at = (
        np.full(q, float(cast(float, m)))
        if np.ndim(m) == 0
        else np.asarray(m, dtype=float)
    )
    if m_at.shape != (q,):
        raise MethodIncompatibility(
            f"{_FN}: m has {m_at.size} value(s) for {q} mediator(s).",
            recovery_hint="Pass one number, or one per mediator column.",
        )
    mc.refuse_unused(
        _FN,
        "without post_confounders",
        {"confounder_models": confounder_models != "linear" and not md.l_names},
    )
    links = _links(confounder_models, md.l_names)
    for j, link in enumerate(links):
        if link == "logit" and not np.isin(md.L[:, j], (0.0, 1.0)).all():
            raise MethodIncompatibility(
                f"{_FN}: confounder_models='logit' needs a 0/1 confounder, "
                f"{md.l_names[j]!r} is not.",
                recovery_hint="Use 'linear', or pass a text column, which is "
                "expanded into indicators.",
            )
    spec = _Spec(
        effect=effect,
        interaction=bool(interaction),
        cxd=mc.pick(treat_by_covariates, md.c_names, "treat_by_covariates", _FN),
        cxm=mc.pick(mediator_by_covariates, md.c_names, "mediator_by_covariates", _FN),
        lxm=mc.pick(
            mediator_by_confounders, md.l_names, "mediator_by_confounders", _FN
        ),
        l_links=links,
        levels=(a0, a1),
        at=at,
        m=m_at,
    )
    system = _System(md, spec)
    par = system.fit()
    eff = system.values(par)
    names = system.names()
    info: Dict[str, Any] = {"n_dropped": md.n_dropped}
    if inference == "robust":
        cov, phi = system.covariance(par, eff)
        detail = mc.effect_table(names, eff, alpha, cov=cov)
        info["influence_functions"] = pd.DataFrame(phi, columns=names)
    else:

        def again(b: mc.MedData) -> Dict[str, float]:
            sub = _System(b, spec)
            return dict(zip(names, sub.values(sub.fit())))

        draws, failed = mc.bootstrap_draws(
            md, again, names, n_boot=n_boot, seed=seed, function=_FN
        )
        cov = np.atleast_2d(np.cov(draws, rowvar=False))
        detail = mc.effect_table(names, eff, alpha, draws=draws)
        info.update(n_boot=int(n_boot), n_boot_failed=failed)
    headline = {
        "natural": "NIE",
        "paths": "total",
        "cde": "CDE",
        "interventional": "IIE",
    }[effect]
    info.update(
        estimator="regression with residuals" if has_l else "linear models",
        effect=effect,
        interaction=bool(interaction),
        mediators=[[md.m_names[j] for j in b] for b in md.blocks],
        post_confounders=md.l_names,
        confounder_models=links,
        treat_by_covariates=[md.c_names[j] for j in spec.cxd],
        mediator_by_covariates=[md.c_names[j] for j in spec.cxm],
        mediator_by_confounders=[md.l_names[j] for j in spec.lxm],
        treat_values=(a0, a1),
        at=at,
        m=m_at.tolist() if effect == "cde" else None,
        inference=inference,
        vcov_effects=pd.DataFrame(cov, index=names, columns=names),
        **_coefficients(system, par, treat),
    )
    result = mc.make_result(
        detail,
        headline,
        method="Mediation analysis with linear models",
        estimand=headline if headline != "total" else "Total effect (paths in detail)",
        alpha=alpha,
        n_obs=md.n,
        model_info=info,
        citation_key="mediate_linear",
    )
    return mc.provenance(
        result,
        data,
        _FN,
        {
            "y": y,
            "treat": treat,
            "mediators": mediators,
            "covariates": list(covariates or []),
            "effect": effect,
            "post_confounders": list(post_confounders or []),
            "interaction": bool(interaction),
            "treat_by_covariates": treat_by_covariates,
            "mediator_by_covariates": mediator_by_covariates,
            "mediator_by_confounders": mediator_by_confounders,
            "treat_values": (a0, a1),
            "at": at,
            "inference": inference,
            "weights": weights,
            "cluster": cluster,
            "alpha": alpha,
            "seed": seed,
        },
    )


def _coefficients(sys: _System, par: Dict[str, Any], treat: str) -> Dict[str, Any]:
    """Named coefficients. Covariates are centred, confounders residualized."""
    md, s = sys.md, sys.s
    dc = [f"{treat}:{md.c_names[j]}" for j in s.cxd]
    z_names = ["_cons", treat] + md.c_names + dc
    fits = {}
    for j, g in zip(sys.upto, par["gammas"]):
        ms = [md.m_names[c] for b in md.blocks[:j] for c in b]
        labels = ["_cons", treat] + ms
        if s.interaction:
            labels += [f"{treat}:{v}" for v in ms]
        labels += md.c_names + dc
        labels += [f"{v}:{md.c_names[c]}" for v in ms for c in s.cxm]
        labels += md.l_names + [f"{v}:{md.l_names[c]}" for v in ms for c in s.lxm]
        fits[j] = pd.Series(g, index=labels)
    return {
        "outcome_coef": fits if len(fits) > 1 else next(iter(fits.values())),
        "mediator_coef": pd.DataFrame(par["beta"], index=z_names, columns=md.m_names),
        "covariate_means": dict(zip(md.c_names, (float(v) for v in par["mu"]))),
    }


CausalResult._CITATIONS["mediate_linear"] = (
    "@book{wodtke2026causal,\n"
    "  title={Causal Mediation Analysis},\n"
    "  author={Wodtke, Geoffrey T. and Zhou, Xiang},\n"
    "  publisher={Cambridge University Press},\n"
    "  year={2026}\n"
    "}"
)
