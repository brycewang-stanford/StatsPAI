"""Count regression beyond Poisson and the negative binomial.

``sp.count_reg`` fits one likelihood assembled from two choices: the
distribution of the count (``dist=``) and the way it is observed
(``truncate=`` / ``censor=`` / ``inflate=`` / ``heap=``). ``sp.gnbreg``,
``sp.gpoisson`` and ``sp.cpoisson`` are the same estimator under the names
Stata users look for.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._input_validation import offset_rule, require_choice, weight_rule
from ..core._call_record import records_call
from ._count_fit import build_sample, count_vcov, fit_count
from ._count_observe import INFLATE_LINKS, Observation
from ._count_pmf import resolve_dist
from ._count_results import CountRegResults, assemble_count_result, nested_power_tests
from ._count_results import refuse_count as _refuse

__all__ = ["CountRegResults", "count_reg", "gnbreg", "gpoisson", "cpoisson"]

Limit = Union[int, float, str, None]


def _limits(
    who: str, value: Any, what: str, columns: bool
) -> Optional[Tuple[Limit, Limit]]:
    """``(ll, ul)`` with each entry None, a count or (for censoring) a column."""
    if value is None:
        return None
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise _refuse(
            who,
            f"{what}={value!r} must be a pair (lower, upper).",
            f"Write {what}=(0, None) for a lower limit of 0 and no upper one.",
        )
    out: List[Limit] = []
    for v in value:
        if v is None or (columns and isinstance(v, str)):
            out.append(v)
            continue
        if isinstance(v, str) or float(v) != int(v) or int(v) < 0:
            raise _refuse(
                who,
                f"the limit {v!r} of {what}= must be a non-negative integer"
                + (" or a column name." if columns else "."),
                f"For instance {what}=(0, None).",
            )
        out.append(int(v))
    if out == [None, None]:
        raise _refuse(who, f"{what}=(None, None) sets no limit.", f"Drop {what}=.")
    lo, hi = out
    if isinstance(lo, int) and isinstance(hi, int) and hi - lo < 1 + (not columns):
        raise _refuse(
            who, f"{what}={value!r} leaves no count in between.", "Widen the limits."
        )
    return lo, hi


def _heap_spec(
    who: str, heap: Any, heap_x: Any, method: str, width: Any
) -> Tuple[List[int], Dict[str, List[str]], List[int]]:
    from ._zi_design import equation_terms

    valid = ("rescaled", "interval", "interval_uniform")
    if method not in valid:
        raise _refuse(
            who,
            f"heap_method={method!r} is not one of {list(valid)}.",
            "Use heap_method='rescaled' (Stata heapr).",
        )
    units = [int(h) for h in np.atleast_1d(np.asarray(heap, dtype=float))]
    if any(h < 2 for h in units) or len(set(units)) != len(units):
        raise _refuse(
            who,
            f"heap={heap!r} must list distinct multiples of at least 2.",
            "Use heap=[5] when reports cluster on multiples of five.",
        )
    if method == "rescaled":
        if width is not None:
            raise _refuse(
                who,
                "heap_width= belongs to the interval methods.",
                "Drop heap_width=, or use heap_method='interval'.",
            )
        terms = [] if heap_x is None else equation_terms(heap_x)
        return units, {f"heap{h}": list(terms) for h in units}, []
    if heap_x is not None:
        raise _refuse(
            who,
            "heap_x= belongs to heap_method='rescaled'.",
            "The interval methods have no heaping equation.",
        )
    half = (
        [h // 2 for h in units]
        if width is None
        else [int(v) for v in np.atleast_1d(np.asarray(width, dtype=float))]
    )
    if len(half) != len(units) or any(d < 0 or 2 * d > h for d, h in zip(half, units)):
        raise _refuse(
            who,
            f"heap_width={width!r} needs one half-width per heap, at most half "
            "the heap.",
            "Leave heap_width=None for floor(heap / 2).",
        )
    return units, {}, half


def _fit(
    who: str,
    formula: Optional[str],
    data: Any,
    y: Optional[str],
    x: Any,
    dist: str,
    *,
    lnalpha: Any = None,
    inflate: Any = None,
    inflate_link: str = "logit",
    truncate: Any = None,
    censor: Any = None,
    heap: Any = None,
    heap_x: Any = None,
    heap_method: str = "rescaled",
    heap_width: Any = None,
    exposure: Optional[str] = None,
    offset: Optional[str] = None,
    vce: Any = None,
    cluster: Any = None,
    weights: Optional[str] = None,
    weights_as: Optional[str] = None,
    maxiter: int = 200,
    alpha: float = 0.05,
) -> CountRegResults:
    from ..core._agent_summary import resolve_weights_as
    from ..core._vcov_spec import parse_se_request
    from ._count_vce import split_opg_request
    from ._zi_design import equation_terms

    d = resolve_dist(dist, who)
    given = {
        "truncate": truncate is not None,
        "censor": censor is not None,
        "inflate": inflate is not None,
        "heap": heap is not None,
    }
    chosen = [k for k, v in given.items() if v]
    if len(chosen) > 1:
        raise _refuse(
            who,
            f"{' and '.join(k + '=' for k in chosen)} cannot be combined.",
            "Choose one observation mechanism per model.",
        )
    if heap is None and (heap_x is not None or heap_width is not None):
        raise _refuse(who, "heap_x= / heap_width= need heap=.", "Pass heap=[5].")
    equations: Dict[str, Sequence[str]] = {}
    if lnalpha is not None:
        if d.varying < 0:
            raise _refuse(
                who,
                f"lnalpha= (regressors of the log dispersion) is not available "
                f"with dist={d.name!r}.",
                "Use dist='nb2', 'nb1' or 'pig'.",
            )
        equations[d.anc[d.varying]] = equation_terms(lnalpha)
    if inflate is not None:
        if inflate_link not in INFLATE_LINKS:
            raise _refuse(
                who,
                f"inflate_link={inflate_link!r} is not one of {list(INFLATE_LINKS)}.",
                "Use inflate_link='logit'.",
            )
        equations["inflate"] = equation_terms(inflate)
    units: List[int] = []
    half: List[int] = []
    if heap is not None:
        units, eqs, half = _heap_spec(who, heap, heap_x, heap_method, heap_width)
        equations.update(eqs)
    trunc = _limits(who, truncate, "truncate", False)
    cens = _limits(who, censor, "censor", True)

    weights_as = resolve_weights_as(
        weights_as,
        has_weights=weights is not None,
        native="frequency",
        entry=f"sp.{who}",
    )
    if weights_as == "sampling" and cluster is None and vce is None:
        vce = "robust"
    vce, opg = split_opg_request(vce, cluster, weights, who)
    req = parse_se_request(
        vce,
        cluster,
        function=who,
        supported=("nonrobust", "robust", "hc0", "hc1", "cluster"),
    )
    s = build_sample(
        who,
        data,
        formula,
        y,
        x,
        equations,
        exposure=exposure,
        offset=offset,
        weights=weights,
        cluster=req.cluster,
        extra=[v for v in (cens or ()) if isinstance(v, str)],
    )
    if trunc is not None:
        lo, hi = trunc
        out = np.zeros(s.y.size, dtype=bool)
        if lo is not None:
            out |= s.y <= float(lo)
        if hi is not None:
            out |= s.y >= float(hi)
        if out.any():
            raise _refuse(
                who,
                f"{int(out.sum())} observation(s) of {s.dep_var!r} lie outside the "
                f"truncation limits {truncate!r}; a truncated sample cannot "
                "contain them.",
                "Drop those rows or change truncate=.",
            )
    if cens is not None:
        cens = tuple(  # type: ignore[assignment]
            s.extra[v] if isinstance(v, str) else v for v in cens
        )
    if inflate is not None and not np.any(s.y == 0):
        raise _refuse(who, "the outcome has no zero to inflate.", "Drop inflate=.")
    ob = Observation(
        d,
        truncate=trunc,  # type: ignore[arg-type]
        censor=cens,
        inflate_link=inflate_link if inflate is not None else None,
        heap=tuple(units),
        heap_method=heap_method,
        heap_width=tuple(half),
    )
    res = fit_count(ob, s, maxiter=maxiter, who=who)
    V, n_obs = count_vcov(res, s, req.kind, weights_as, who, opg)
    kinds = {
        "truncate": "truncated",
        "censor": "censored",
        "inflate": "zero-inflated",
        "heap": "heaped",
    }
    label = d.label if not chosen else f"{d.label}, {kinds[chosen[0]]}"
    info: Dict[str, Any] = {
        "model_type": label,
        "mechanism": chosen[0] if chosen else None,
        "vce": "opg" if opg else req.kind,
        "robust": "opg" if opg else req.kind,
        "cluster": req.cluster,
        "exposure": exposure,
        "offset": offset,
        "weights": weights,
        "weights_as": weights_as,
    }
    if formula is not None:
        info["formula"] = formula
    if s.clusters is not None:
        info["n_clusters"] = int(len(pd.unique(s.clusters)))
    if trunc is not None:
        info["truncate"] = trunc
    if cens is not None:
        lo_hit, hi_hit = _censored_counts(s.y, cens)
        info.update(
            censor=tuple(censor),
            n_left_censored=lo_hit,
            n_right_censored=hi_hit,
            n_uncensored=int(s.y.size - lo_hit - hi_hit),
        )
    if inflate is not None:
        info.update(inflate_link=inflate_link, n_zero=int(np.sum(s.y == 0)))
    if units:
        info.update(heap=units, heap_method=heap_method, heap_width=half or None)
    if d.name == "nbp":
        info["lr_power"] = nested_power_tests(s, ob, res.fit.ll, maxiter, who)
    if weights is not None:
        from ..core._agent_summary import note_weight_diagnostics

        note_weight_diagnostics(
            info,
            s.weights,
            (
                "cluster"
                if s.clusters is not None
                else ("classical" if req.kind == "nonrobust" else "robust")
            ),
            entry=f"sp.{who}",
            robust_option="vce='robust' (Stata [pw=])",
            classical_reading="frequency weights (Stata [fw=])",
            classical_assumption=(
                "frequencies (each row standing for w identical observations)"
            ),
            cluster_keys=s.clusters,
            cluster=req.cluster,
            weights_as=weights_as,
        )
    return assemble_count_result(who, ob, s, res, V, n_obs, info, alpha)


def _censored_counts(y: np.ndarray, limits: Any) -> Tuple[int, int]:
    lo, hi = limits
    left = 0 if lo is None else int(np.sum(y <= lo))
    right = 0 if hi is None else int(np.sum(y >= hi))
    return left, right


@records_call("count_reg")
@offset_rule("count_reg", drop=False)
@weight_rule("count_reg", recorded=True)
def count_reg(
    formula: Optional[str] = None,
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    x: Optional[Sequence[str]] = None,
    dist: str = "nb2",
    *,
    lnalpha: Optional[Sequence[str]] = None,
    inflate: Optional[Sequence[str]] = None,
    inflate_link: str = "logit",
    truncate: Optional[Tuple[Optional[int], Optional[int]]] = None,
    censor: Optional[Tuple[Limit, Limit]] = None,
    heap: Optional[Sequence[int]] = None,
    heap_x: Optional[Sequence[str]] = None,
    heap_method: str = "rescaled",
    heap_width: Optional[Sequence[int]] = None,
    exposure: Optional[str] = None,
    offset: Optional[str] = None,
    vce: Optional[str] = None,
    cluster: Optional[str] = None,
    weights: Optional[str] = None,
    weights_as: Optional[str] = None,
    maxiter: int = 200,
    alpha: float = 0.05,
) -> CountRegResults:
    """Count regression with a choice of distribution and of observation.

    ``E(Y | x) = exp(x'b)`` for every distribution, so the coefficients are
    comparable across ``dist=`` and read as log incidence-rate ratios.

    Parameters
    ----------
    formula : str, optional
        ``"y ~ x1 + x2"`` for the log mean.
    data : pd.DataFrame
    y : str, optional
        Outcome column, with ``x=``, in place of a formula.
    x : list of str, optional
        Regressors; a constant is added.
    dist : {'nb2', 'poisson', 'nb1', 'nbp', 'gpoisson', 'famoye', 'waring', \
'pig'}, default 'nb2'
        Distribution of the count. ``'nb2'`` variance ``mu (1 + alpha mu)``;
        ``'nb1'`` ``mu (1 + delta)``; ``'nbp'`` ``mu (1 + theta mu^(P-1))``
        with ``P`` estimated (Stata ``nbregp``); ``'gpoisson'`` Consul's
        generalized Poisson, ``mu / (1 - delta)^2``, which allows
        underdispersion (``gpoisson``); ``'famoye'`` the generalized
        negative binomial of Famoye (``nbregf``); ``'waring'`` the
        generalized Waring (``nbregw``); ``'pig'`` the Poisson-inverse
        Gaussian (``pigreg``).
    lnalpha : list of str, optional
        Regressors of the log dispersion, for ``'nb2'`` (Stata ``gnbreg``),
        ``'nb1'`` and ``'pig'``.
    inflate : list of str, optional
        Regressors of the probability of a structural zero (``['1']`` for a
        constant alone): ``zip``, ``zinb``, ``zigp``, ``zinbregp`` ...
    inflate_link : {'logit', 'probit', 'cloglog', 'loglog'}, default 'logit'
    truncate : (int or None, int or None), optional
        ``(ll, ul)``: only counts ``ll < y < ul`` are in the sample.
        ``(0, None)`` is zero truncation.
    censor : (limit or None, limit or None), optional
        ``(ll, ul)``, each a number or a column: a ``y`` at or below ``ll``
        (at or above ``ul``) says only that the count is in that tail.
    heap : list of int, optional
        Multiples the reported counts cluster on, e.g. ``[5, 10]``.
    heap_x : list of str, optional
        Regressors of the heaping probabilities (``'rescaled'`` only).
    heap_method : {'rescaled', 'interval', 'interval_uniform'}, \
default 'rescaled'
        ``'rescaled'``: a mixture of exact reports and reports in units of
        the heap (Stata ``heapr``). ``'interval'`` / ``'interval_uniform'``:
        a reported multiple stands for the counts within a half-width of it,
        with triangular / equal weights (``heapcr``).
    heap_width : list of int, optional
        Half-width per heap for the interval methods, default
        ``floor(heap / 2)``.
    exposure, offset : str, optional
        ``ln(exposure)`` / ``offset`` enters the log mean with coefficient 1.
    vce : {None, 'oim', 'robust', 'cluster', 'opg', 'hc0', 'hc1'}, optional
        ``'robust'`` is Stata's (``N/(N-1)``), ``'cluster'`` ``G/(G-1)``.
    cluster : str, optional
    weights : str, optional
        Weights of the log-likelihood.
    weights_as : {'frequency', 'sampling'}, optional
        What they are (see :func:`statspai.nbreg`).
    maxiter : int, default 200
    alpha : float, default 0.05

    Returns
    -------
    CountRegResults
        Every parameter in ``params``; ``predict(data, what=)``,
        ``irr()``; ``model_info``: ``ancillary`` (natural scale),
        ``lr_poisson`` (test against the Poisson version), ``lr_power``
        (``P = 1`` and ``P = 2``, for ``'nbp'``), ``ll``, ``pseudo_r2``.

    Notes
    -----
    The constant-only model behind ``lr_chi2`` and ``pseudo_r2`` keeps the
    ancillary, inflation and heaping equations whole, as Stata does.

    Differences from the community-contributed Stata commands, found by
    evaluating them on the same data:

    * ``nbregw`` / ``zinbregw`` print for ``/lnrhom2`` and ``rho`` the
      standard error of ``ln(rho - 1)``; here it is that of ``ln(rho - 2)``,
      the parameter shown. Theirs is ``(rho - 2) / (rho - 1)`` times ours.
    * ``nbregf`` / ``zinbregf`` write the mean as ``theta exp(x'b)``, so
      their constant is ours minus ``ln theta``.
    * ``heapcr`` without ``uniform`` gives the count at distance ``d`` from
      the report the weight ``d / (D + 1)^2``, which grows with the
      distance; ``'interval'`` uses ``(D + 1 - d) / (D + 1)^2``. The two
      agree at half-width 1 and the ``uniform`` versions agree always.
    * Official ``cpoisson`` (Stata 18.0) with both limits binding does not
      return the sum of the one-sided contributions; with one limit it and
      this function agree.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> n = 800
    >>> df = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n)})
    >>> mu = np.exp(0.8 + 0.4 * df["x"])
    >>> df["y"] = rng.poisson(mu * rng.gamma(2.0, 0.5, n))
    >>> fit = sp.count_reg("y ~ x", data=df, dist="nb2", lnalpha=["z"])
    >>> bool(abs(fit.params["x"] - 0.4) < 0.1)
    True
    >>> zero = rng.random(n) < 0.3
    >>> df["y0"] = np.where(zero, 0, df["y"])
    >>> zi = sp.count_reg("y0 ~ x", data=df, dist="gpoisson", inflate=["z"])
    >>> list(zi.params.index)[-2:]
    ['inflate:Intercept', 'inflate:z']

    References
    ----------
    [@cameron2013regression; @hardin2014regression; @harris2012modeling;
    @harris2014modeling; @cummings2015modeling]
    """
    require_choice(
        inflate_link,
        ("logit", "probit", "cloglog", "loglog"),
        argument="inflate_link",
        function="count_reg",
    )
    require_choice(
        heap_method,
        ("rescaled", "interval", "interval_uniform"),
        argument="heap_method",
        function="count_reg",
    )
    return _fit(
        "count_reg",
        formula,
        data,
        y,
        x,
        dist,
        lnalpha=lnalpha,
        inflate=inflate,
        inflate_link=inflate_link,
        truncate=truncate,
        censor=censor,
        heap=heap,
        heap_x=heap_x,
        heap_method=heap_method,
        heap_width=heap_width,
        exposure=exposure,
        offset=offset,
        vce=vce,
        cluster=cluster,
        weights=weights,
        weights_as=weights_as,
        maxiter=maxiter,
        alpha=alpha,
    )


@records_call("gnbreg")
@offset_rule("gnbreg", drop=False)
@weight_rule("gnbreg", recorded=True)
def gnbreg(
    formula: Optional[str] = None,
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    x: Optional[Sequence[str]] = None,
    lnalpha: Optional[Sequence[str]] = None,
    *,
    exposure: Optional[str] = None,
    offset: Optional[str] = None,
    vce: Optional[str] = None,
    cluster: Optional[str] = None,
    weights: Optional[str] = None,
    weights_as: Optional[str] = None,
    maxiter: int = 200,
    alpha: float = 0.05,
) -> CountRegResults:
    """Generalized negative binomial: the dispersion has regressors too.

    ``Var(Y) = mu (1 + alpha_i mu)`` with ``ln alpha_i = z_i'g`` (Stata
    ``gnbreg y x, lnalpha(z)``). :func:`count_reg` with ``dist='nb2'``.

    Parameters
    ----------
    formula : str, optional
        ``"y ~ x1 + x2"`` for the log mean.
    data : pd.DataFrame
    y : str, optional
    x : list of str, optional
        Regressors, in place of a formula.
    lnalpha : list of str, optional
        Regressors of ``ln alpha``; a constant is added. ``None`` is
        ``nbreg``.
    exposure, offset : str, optional
    vce : {None, 'oim', 'robust', 'cluster', 'opg', 'hc0', 'hc1'}, optional
    cluster : str, optional
    weights : str, optional
    weights_as : {'frequency', 'sampling'}, optional
    maxiter : int, default 200
    alpha : float, default 0.05

    Returns
    -------
    CountRegResults
        Coefficients, then ``lnalpha:Intercept``, ``lnalpha:z`` ...

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(2)
    >>> n = 2000
    >>> df = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n)})
    >>> a = np.exp(-0.5 + 0.8 * df["z"])
    >>> df["y"] = rng.poisson(np.exp(1 + 0.3 * df["x"]) * rng.gamma(1 / a, a))
    >>> fit = sp.gnbreg("y ~ x", data=df, lnalpha=["z"])
    >>> bool(abs(fit.params["lnalpha:z"] - 0.8) < 0.2)
    True

    References
    ----------
    [@cameron2013regression]
    """
    return _fit(
        "gnbreg",
        formula,
        data,
        y,
        x,
        "nb2",
        lnalpha=lnalpha,
        exposure=exposure,
        offset=offset,
        vce=vce,
        cluster=cluster,
        weights=weights,
        weights_as=weights_as,
        maxiter=maxiter,
        alpha=alpha,
    )


@records_call("gpoisson")
@offset_rule("gpoisson", drop=False)
@weight_rule("gpoisson", recorded=True)
def gpoisson(
    formula: Optional[str] = None,
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    x: Optional[Sequence[str]] = None,
    *,
    inflate: Optional[Sequence[str]] = None,
    inflate_link: str = "logit",
    exposure: Optional[str] = None,
    offset: Optional[str] = None,
    vce: Optional[str] = None,
    cluster: Optional[str] = None,
    weights: Optional[str] = None,
    weights_as: Optional[str] = None,
    maxiter: int = 200,
    alpha: float = 0.05,
) -> CountRegResults:
    """Generalized Poisson regression, for over- or underdispersed counts.

    ``Var(Y) = mu / (1 - delta)^2``: ``delta > 0`` is overdispersion,
    ``delta < 0`` underdispersion, 0 the Poisson (Stata ``gpoisson``, and
    ``zigp`` with ``inflate=``). :func:`count_reg` with ``dist='gpoisson'``.

    Parameters
    ----------
    formula : str, optional
        ``"y ~ x1 + x2"`` for the log mean.
    data : pd.DataFrame
    y : str, optional
    x : list of str, optional
        Regressors, in place of a formula.
    inflate : list of str, optional
        Regressors of the probability of a structural zero.
    inflate_link : {'logit', 'probit', 'cloglog', 'loglog'}, default 'logit'
    exposure, offset : str, optional
    vce : {None, 'oim', 'robust', 'cluster', 'opg', 'hc0', 'hc1'}, optional
    cluster : str, optional
    weights : str, optional
    weights_as : {'frequency', 'sampling'}, optional
    maxiter : int, default 200
    alpha : float, default 0.05

    Returns
    -------
    CountRegResults
        Coefficients, then ``atanhdelta``; ``model_info['ancillary']`` has
        ``delta`` and ``model_info['lr_poisson']`` the LR test of
        ``delta = 0`` (``chi2(1)``: 0 is not on the boundary).

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(3)
    >>> df = pd.DataFrame({"x": rng.normal(size=800)})
    >>> df["y"] = rng.binomial(8, 1 / (1 + np.exp(0.5 - 0.3 * df["x"])))
    >>> fit = sp.gpoisson("y ~ x", data=df)  # binomial: underdispersed
    >>> bool(fit.params["atanhdelta"] < 0)
    True

    References
    ----------
    [@harris2012modeling]
    """
    require_choice(
        inflate_link,
        ("logit", "probit", "cloglog", "loglog"),
        argument="inflate_link",
        function="gpoisson",
    )
    return _fit(
        "gpoisson",
        formula,
        data,
        y,
        x,
        "gpoisson",
        inflate=inflate,
        inflate_link=inflate_link,
        exposure=exposure,
        offset=offset,
        vce=vce,
        cluster=cluster,
        weights=weights,
        weights_as=weights_as,
        maxiter=maxiter,
        alpha=alpha,
    )


@records_call("cpoisson")
@offset_rule("cpoisson", drop=False)
@weight_rule("cpoisson", recorded=True)
def cpoisson(
    formula: Optional[str] = None,
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    x: Optional[Sequence[str]] = None,
    ll: Limit = None,
    ul: Limit = None,
    *,
    dist: str = "poisson",
    exposure: Optional[str] = None,
    offset: Optional[str] = None,
    vce: Optional[str] = None,
    cluster: Optional[str] = None,
    weights: Optional[str] = None,
    weights_as: Optional[str] = None,
    maxiter: int = 200,
    alpha: float = 0.05,
) -> CountRegResults:
    """Censored Poisson regression (Stata ``cpoisson``).

    A count recorded as "``ul`` or more" contributes ``Pr(Y >= ul)``, one
    recorded as "``ll`` or fewer" ``Pr(Y <= ll)``. :func:`count_reg` with
    ``censor=(ll, ul)``; ``dist='nb2'`` is the censored negative binomial.

    Parameters
    ----------
    formula : str, optional
        ``"y ~ x1 + x2"`` for the log mean.
    data : pd.DataFrame
    y : str, optional
    x : list of str, optional
        Regressors, in place of a formula.
    ll : int or str, optional
        Lower limit, a number or a column with one limit per row (missing
        rows are dropped); ``y <= ll`` is left-censored.
    ul : int or str, optional
        Upper limit; ``y >= ul`` is right-censored.
    dist : str, default 'poisson'
        Any distribution of :func:`count_reg`.
    exposure, offset : str, optional
    vce : {None, 'oim', 'robust', 'cluster', 'opg', 'hc0', 'hc1'}, optional
    cluster : str, optional
    weights : str, optional
    weights_as : {'frequency', 'sampling'}, optional
    maxiter : int, default 200
    alpha : float, default 0.05

    Returns
    -------
    CountRegResults
        ``model_info`` counts the censored observations
        (``n_left_censored``, ``n_right_censored``, ``n_uncensored``).

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(4)
    >>> df = pd.DataFrame({"x": rng.normal(size=1500)})
    >>> df["y"] = rng.poisson(np.exp(1 + 0.4 * df["x"])).clip(max=4)
    >>> fit = sp.cpoisson("y ~ x", data=df, ul=4)  # "4 or more"
    >>> bool(abs(fit.params["x"] - 0.4) < 0.1)
    True

    References
    ----------
    [@cameron2013regression]
    """
    if ll is None and ul is None:
        raise _refuse(
            "cpoisson",
            "no censoring limit was given.",
            "Pass ul= (counts of ul or more) or ll=; sp.poisson has no censoring.",
        )
    return _fit(
        "cpoisson",
        formula,
        data,
        y,
        x,
        dist,
        censor=(ll, ul),
        exposure=exposure,
        offset=offset,
        vce=vce,
        cluster=cluster,
        weights=weights,
        weights_as=weights_as,
        maxiter=maxiter,
        alpha=alpha,
    )
