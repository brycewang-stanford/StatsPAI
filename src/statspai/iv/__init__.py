"""
statspai.iv — the unified Instrumental Variables namespace.

The goal of this subpackage is to be the single entry point for every
IV-flavoured workflow in StatsPAI, regardless of which sub-module the
underlying implementation lives in.

The subpackage itself is **callable**::

    sp.iv("y ~ (d ~ z) + x", data=df)                   # 2SLS (default)
    sp.iv("y ~ (d ~ z) + x", data=df, method="liml")    # LIML
    sp.iv(method="kernel", y=..., endog=..., instruments=..., data=df)
    sp.iv.fit(...)         # equivalent (fit = _dispatch alias)
    sp.iv.kernel_iv(...)   # individual estimators still reachable

That callable is provided by a tiny ``ModuleType`` subclass installed via
``sys.modules[__name__].__class__`` (the standard PEP 562-style trick).

Options of the k-class formula path (2SLS / LIML / Fuller / GMM / JIVE)
are those of :func:`statspai.regression.iv.iv`; the ones most often asked
about:

- ``robust=`` / ``vce=`` (``'nonrobust'``, ``'robust'`` = HC1,
  ``'hc0'`` - ``'hc3'``) and ``cluster=`` (one or more column names);
  ``vce='cr2'`` / ``'cr3'`` / ``'wild'`` / ``'conley'`` run through
  :func:`statspai.ivreg` (2SLS only).
- ``small=True`` (default): small-sample statistics, Stata's
  ``ivregress ..., small`` (``N - K`` divisor, HC1, t / F). Stata's
  ``ivregress`` *without* ``small`` is ``small=False`` (``N`` divisor,
  HC0, z / chi2). R ``AER::ivreg``, ``fixest`` and ``ivreg2, small`` use
  the small-sample convention, hence the default.
- ``weights=`` with ``weights_as='analytic'`` (``[aw=]``, the default
  reading), ``'sampling'`` (``[pw=]``) or ``'frequency'`` (``[fw=]``).

Sub-method coverage (``method=`` keyword, all aliases lowercased):

- **K-class formula path** (``regression.iv``):
  ``2sls`` / ``tsls`` / ``iv``,  ``liml``,  ``fuller``,  ``gmm``,  ``jive``.
- **Modern JIVE variants** (``iv.jive_variants``):
  ``jive1``, ``ujive``, ``ijive``, ``rjive``.
- **Many-weak** (``iv.many_weak``):
  ``jive_mw``, ``many_weak_ar``.
- **Lasso / post-Lasso**:
  ``lasso`` (``regression.advanced_iv.lasso_iv``),
  ``rlasso`` / ``rigorous_lasso`` (``rlasso.rlasso_iv`` — faithful
  ``hdm::rlassoIV`` port; instrument selection by default, double
  selection when ``exog=`` controls are given),
- **ML / nonparametric**:
  ``kernel`` (``iv.kernel_iv``), ``npiv`` (``iv.npiv``),
  ``ivdml`` (``iv.ivdml``), ``deepiv`` (``deepiv.deepiv``, optional).
- **Bayesian** (``iv.bayesian_iv``):  ``bayes`` / ``bayesian``.
- **LATE / MTE**:
  ``continuous_late`` (``iv.continuous_late``),
  ``mte`` (``iv.mte``),
  ``ivmte_bounds`` (``iv.ivmte_lp``).
- **Quantile IV** (``regression.iv_quantile``):  ``ivqreg`` / ``quantile``.
- **Plausibly exogenous sensitivity** (``iv.plausibly_exogenous``):
  ``plausibly_exog_uci`` / ``plausibly_exog_ltz``.
- **Shift-share** (``bartik``):  ``shift_share`` / ``bartik``.

Diagnostics (``anderson_rubin_test``, ``effective_f_test``,
``kleibergen_paap_rk``, ``sanderson_windmeijer``, ``conditional_lr_test``)
remain standalone — they are not estimators and intentionally do not show
up in the ``method=`` table.

References
----------
Angrist, J. D., Imbens, G. W. and Rubin, D. B. (1996). Identification
of Causal Effects Using Instrumental Variables. *Journal of the
American Statistical Association*. doi:10.1080/01621459.1996.10476902
[@angrist1996identification]

Angrist, J. D. and Pischke, J.-S. (2009). *Mostly Harmless
Econometrics: An Empiricist's Companion*. Princeton University Press.
[@angrist2009mostly]

Examples
--------
>>> import numpy as np
>>> import pandas as pd
>>> import statspai as sp
>>> rng = np.random.default_rng(0)
>>> n = 200
>>> z1, z2, x1, u = (rng.normal(size=n), rng.normal(size=n),
...                  rng.normal(size=n), rng.normal(size=n))
>>> d = 0.7 * z1 + 0.5 * z2 + 0.3 * x1 + u + rng.normal(size=n)
>>> y = 1.0 + 1.5 * d + 0.4 * x1 + u + rng.normal(size=n)
>>> df = pd.DataFrame({"y": y, "d": d, "z1": z1, "z2": z2, "x1": x1})
>>> # Standard 2SLS with a rich diagnostic panel
>>> res = sp.iv("y ~ (d ~ z1 + z2) + x1", data=df)
>>> bool(res.params["d"] > 0)
True

>>> # Sensitivity to exclusion-restriction violations
>>> chr = sp.iv(
...     method="plausibly_exog_ltz",
...     y="y", endog="d", instruments=["z1", "z2"],
...     gamma_mean=0.0, gamma_var=0.01, data=df,
... )

>>> # Marginal treatment effects (binary endogenous treatment)
>>> prop = 1 / (1 + np.exp(-(0.8 * z1 + 0.3 * x1 + u)))
>>> dbin = (rng.uniform(size=n) < prop).astype(float)
>>> ybin = 1.0 + 1.5 * dbin + 0.4 * x1 + u + rng.normal(size=n)
>>> df_mte = pd.DataFrame({"y": ybin, "d": dbin, "z": z1, "x": x1})
>>> m = sp.iv(method="mte",
...          y="y", endog="d", instruments=["z"], exog=["x"], data=df_mte)
"""

from __future__ import annotations

import importlib
import inspect as _inspect
import sys
from types import ModuleType
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from .._input_validation import MissingPolicy, checks_input
from ..core._projection import _LARGE
from ..core._projection import residualize as _residualize

# ─── Weak-identification diagnostics ────────────────────────────────────
from ..diagnostics.weak_iv import (
    anderson_rubin_test,
    effective_f_test,
    tF_critical_value,
)
from ..exceptions import MethodIncompatibility
from ..regression.advanced_iv import jive as jive_legacy
from ..regression.advanced_iv import lasso_iv, liml

# ─── Core estimators (re-exports) ───────────────────────────────────────
from ..regression.iv import IVRegression, iv, ivreg

# ─── Plot module (matplotlib imported lazily) ───────────────────────────
from . import plot  # noqa: F401

# ─── Bayesian IV (Chernozhukov-Hong 2003) ────────────────────────────────
from .bayesian_iv import BayesianIVResult, bayesian_iv
from .continuous_late import ContinuousLATEResult, continuous_iv_late

# ─── Design-based recentred formula instruments (Borusyak-Hull) ─────────
from .expected_instrument import ExpectedInstrumentResult, expected_instrument

# ─── v1.14 modern reporting bundle (R `ivDiag` analogue) ─────────────────
from .iv_diag import IVDiagResult, iv_compare, iv_diag
from .ivdml import IVDMLResult, ivdml

# ─── MST sharp identified bounds (LP-based) ─────────────────────────────
from .ivmte_lp import IVMTEBounds, ivmte_bounds

# ─── JIVE variants ──────────────────────────────────────────────────────
from .jive_variants import JIVEResult, ijive, jive1, rjive, ujive

# ─── v0.10 IV frontier: Kernel IV / Continuous LATE / IVDML ─────────────
from .kernel_iv import KernelIVResult, kernel_iv

# ─── Many-weak-instrument inference (Mikusheva-Sun 2024) ────────────────
from .many_weak import ManyWeakIVResult
from .many_weak import jive as jive_mw
from .many_weak import many_weak_ar

# ─── Marginal Treatment Effects ─────────────────────────────────────────
from .mte import MTEResult, mte

# ─── Non-parametric IV (Newey-Powell 2003) ───────────────────────────────
from .npiv import NPIVResult, npiv

# ─── Plausibly exogenous ────────────────────────────────────────────────
from .plausibly_exogenous import (
    PlausiblyExogenousResult,
    plausibly_exogenous_ltz,
    plausibly_exogenous_uci,
)

# ─── Post-Lasso IV (Belloni-Chen-Chernozhukov-Hansen 2012) ──────────────
from .post_lasso import bch_lambda, bch_selected

# ─── ivreg2-family specification tests after 2SLS ───────────────────────
from .residual_tests import (
    CumbyHuizingaResult,
    PaganHallResult,
    cumby_huizinga,
    pagan_hall,
)
from .spec_tests import CStatisticResult, IVRedundancyResult, c_statistic, iv_redundancy
from .weak_identification import (
    CLRResult,
    KleibergenPaapResult,
    SandersonWindmeijerResult,
    conditional_lr_test,
    kleibergen_paap_rk,
    sanderson_windmeijer,
)

# ─── Weak-IV-robust CIs by grid inversion ───────────────────────────────
from .weak_iv_ci import (
    WeakIVConfidenceSet,
    anderson_rubin_ci,
    conditional_lr_ci,
    k_test_ci,
)
from .zero_first_stage import ZeroFirstStageResult, zero_first_stage

# ─── Shift-share / DeepIV re-exports ────────────────────────────────────
# These stay lazy on purpose.  Importing them eagerly here pollutes the
# parent package during ``import statspai`` because Python attaches
# ``statspai.bartik`` / ``statspai.deepiv`` module objects to the package
# before ``statspai.__getattr__`` has a chance to surface the function-first
# top-level API.  Keep the IV dispatcher working, but only resolve these
# optional families when a caller actually touches ``sp.iv.bartik``,
# ``sp.iv.deepiv`` or dispatches ``method='shift_share'`` / ``'deepiv'``.
_OPTIONAL_IV_EXPORTS = {
    "bartik": ("..bartik", ("bartik", "shift_share_se", "BartikIV", "ssaggregate")),
    "deepiv": ("..deepiv", ("deepiv", "DeepIV")),
}


def _load_optional_exports(group: str) -> Dict[str, Any]:
    """Resolve one optional IV export group and cache the results.

    On success we memoize the imported objects in ``globals()`` so later
    lookups are zero-cost.  On failure we memoize ``None`` placeholders to
    preserve the historical ``sp.iv.deepiv is None`` style fallback when an
    optional dependency is unavailable, while still letting the dispatcher
    raise a clearer method-specific ``ImportError``.
    """
    modpath, names = _OPTIONAL_IV_EXPORTS[group]
    module = None
    try:
        module = importlib.import_module(modpath, package=__name__)
    except Exception:  # pragma: no cover
        values = {name: None for name in names}
    else:
        values = {name: getattr(module, name) for name in names}
    globals().update(values)
    return values


# ═══════════════════════════════════════════════════════════════════════
#  Unified dispatcher — sp.iv(..., method=...)
# ═══════════════════════════════════════════════════════════════════════

# Spellings of the estimator removed in 2.0, refused with a pointer to
# ``rlasso``.
_REMOVED_METHODS = frozenset({"post_lasso", "bch", "bch_lasso"})

# Canonical method name → group it lives in.  Aliases collapse to the
# canonical name during normalisation.
_METHOD_ALIASES: Dict[str, str] = {
    # K-class formula path
    "2sls": "2sls",
    "tsls": "2sls",
    "iv": "2sls",
    "liml": "liml",
    "fuller": "fuller",
    "gmm": "gmm",
    "igmm": "igmm",
    "jive": "jive",  # AIK 1999 within K-class
    # Modern JIVE variants
    "jive1": "jive1",
    "ujive": "ujive",
    "ijive": "ijive",
    "rjive": "rjive",
    # Many-weak
    "jive_mw": "jive_mw",
    "ms_jive": "jive_mw",
    "many_weak_ar": "many_weak_ar",
    "many_weak": "many_weak_ar",
    # Lasso / post-Lasso
    "lasso": "lasso",
    "lasso_iv": "lasso",
    "rlasso": "rlasso",
    "rigorous_lasso": "rlasso",
    "rlasso_iv": "rlasso",
    # ML / nonparametric
    "kernel": "kernel",
    "kernel_iv": "kernel",
    "npiv": "npiv",
    "newey_powell": "npiv",
    "ivdml": "ivdml",
    "dml": "ivdml",
    "deepiv": "deepiv",
    "deep": "deepiv",
    # Bayesian
    "bayes": "bayes",
    "bayesian": "bayes",
    "bayes_iv": "bayes",
    "bayesian_iv": "bayes",
    # LATE / MTE
    "continuous_late": "continuous_late",
    "continuous": "continuous_late",
    "mte": "mte",
    "ivmte_bounds": "ivmte_bounds",
    "ivmte": "ivmte_bounds",
    "mst_bounds": "ivmte_bounds",
    # Quantile IV
    "ivqreg": "ivqreg",
    "quantile": "ivqreg",
    # Plausibly exogenous
    "plausibly_exog_uci": "plausibly_exog_uci",
    "uci": "plausibly_exog_uci",
    "plausibly_exog_ltz": "plausibly_exog_ltz",
    "plausibly_exog": "plausibly_exog_ltz",
    "ltz": "plausibly_exog_ltz",
    # Shift-share
    "shift_share": "shift_share",
    "bartik": "shift_share",
}


def _iv_provenance(
    result: Any,
    formula: Optional[str],
    data: Any,
    method: str,
    cluster: Any,
    kwargs: Dict[str, Any],
) -> Any:
    """Attach the call record (and the listwise-deletion note) to a k-class fit."""
    from ..output._lineage import attach_provenance

    return attach_provenance(
        result,
        function="sp.iv",
        params={
            "formula": formula,
            "method": method,
            "cluster": cluster if isinstance(cluster, (str, list, tuple)) else None,
            "weights": (
                kwargs.get("weights")
                if isinstance(kwargs.get("weights"), str)
                else None
            ),
        },
        data=data,
    )


# Methods that consume a Patsy-style ``"y ~ (endog ~ z) + x"`` formula.
_FORMULA_METHODS = frozenset({"2sls", "liml", "fuller", "gmm", "igmm", "jive"})


@checks_input("iv", outcome=("formula", "y"))
def _dispatch(
    formula: Optional[str] = None,
    data: Any = None,
    *,
    method: str = "2sls",
    augmented_diagnostics: bool = True,
    missing: MissingPolicy = "drop",
    weights: Any = None,
    weights_as: Optional[str] = None,
    small: bool = True,
    **kwargs: Any,
) -> Any:
    """
    Unified IV dispatcher.

    Parameters
    ----------
    formula : str, optional
        ``"y ~ (endog ~ z1 + z2) + x1"``.  Required for k-class methods
        (2sls/liml/fuller/gmm/igmm/jive) when ``y/endog/instruments/exog``
        kwargs are not given.  Ignored by methods that only accept the
        explicit-args style.
    data : DataFrame, optional.
    method : str, default ``'2sls'``
        See :data:`_METHOD_ALIASES` for the full table.  Aliases are
        case-insensitive and ``-``/``_`` are interchangeable.
    augmented_diagnostics : bool, default True
        When the chosen method produces an :class:`EconometricResults`,
        attach Kleibergen-Paap rk, Sanderson-Windmeijer per-endog F, and
        Olea-Pflueger effective F into ``result.diagnostics``.
    weights : str or array-like, optional
        Regression weights for the k-class methods (2sls / liml / fuller /
        gmm / igmm / jive): a column name or one value per row (rows
        with a missing or zero weight are dropped with a warning).
        On their own they are analytic weights, Stata's ``[aw=]``, as in
        ``sp.regress``. Methods that take no weights refuse the argument.
    weights_as : {'analytic', 'frequency', 'sampling'}, optional
        What ``weights`` are. ``'analytic'`` (Stata ``[aw=]``) is what
        ``weights=`` alone means. ``'sampling'`` (Stata ``[pw=]``) gives the
        same coefficients with the heteroskedasticity-robust variance
        unless ``cluster=`` or another variance is asked for, so
        ``sp.iv(f, data=df, weights="w", weights_as="sampling",
        cluster="g", small=False)`` is ``ivregress 2sls ... [pw=w],
        vce(cluster g)``. ``'frequency'`` (Stata ``[fw=]``, k-class
        methods) fits the data with every row repeated
        ``w`` times: non-negative whole numbers, ``nobs = sum(w)``.
    small : bool, default True
        Small-sample statistics for the k-class methods, as Stata's
        ``ivregress ..., small`` (``N - K`` divisor, HC1, a
        ``G/(G-1) * (N-1)/(N-K)`` cluster factor, t / F inference).
        ``small=False`` is ``ivregress`` without ``small`` (``N`` divisor,
        HC0, no cluster factor, z / chi2). Note that Stata's ``ivregress``
        defaults to the large-sample statistics; R ``AER::ivreg``,
        ``fixest`` and ``ivreg2, small`` do not.
    **kwargs
        Method-specific options (e.g. ``fuller_alpha=4`` for Fuller,
        ``bandwidth=`` for Kernel IV, ``n_folds=`` for IVDML). For the
        k-class formula methods (2sls / liml / fuller / gmm / igmm / jive):

        - ``robust`` (str, default ``'nonrobust'``) or its alias ``vce``:
          ``'nonrobust'``, ``'robust'`` (HC1), ``'hc0'`` - ``'hc3'``,
          ``'cluster'``; ``'cr2'`` / ``'cr3'`` / ``'wild'`` / ``'conley'``
          (2SLS only) are the variances of :func:`statspai.ivreg`.
        - ``cluster`` (str or list of str): cluster variable(s); several
          give multiway clustering. ``psd_correct=False`` then reports the
          raw inclusion-exclusion matrix, as Stata ``ivreg2``, instead of
          setting its negative eigenvalues to zero.
        - ``crit_dist`` ({'t', 'normal'}, optional): reference distribution
          of the p-values and limits. The default is t (``t(G - 1)`` when
          clustered) and, under ``small=False``, the normal.
        - ``fuller_alpha`` (float, default 1.0), ``absorb``, ``alpha``,
          ``gmm_vcov``, ``wmatrix``: see :func:`statspai.regression.iv.iv`.
    missing : {'drop', 'raise'} or dict, default 'drop'
        Rows with a missing value in a column the call uses (outcome,
        regressors, weights, cluster). ``'drop'`` deletes them listwise and
        reports the count; ``'raise'`` refuses the data with a
        ``DataInsufficient`` that names each column and its count.
        A dict sets the rule per role, e.g. ``{'response': 'raise',
        'predictors': 'drop'}``: ``'response'`` is the outcome,
        ``'predictors'`` every other column the call uses (weights and
        cluster included), and a role left out is ``'drop'``.

    Returns
    -------
    Result object (type depends on ``method``).

    Raises
    ------
    ValueError
        Unknown ``method``.
    ImportError
        Optional dependency missing (e.g. torch for ``deepiv``).
    """
    if not isinstance(method, str):
        raise TypeError(f"method must be a string, got {type(method).__name__}.")
    # Named in the signature so they are discoverable; the fitters read
    # them from the forwarded options, exactly as before.
    if weights is not None:
        kwargs["weights"] = weights
    if weights_as is not None:
        kwargs["weights_as"] = weights_as
    if small is not True:
        kwargs["small"] = small  # refused by the methods that have no such choice
    key = method.lower().strip().replace("-", "_")
    if key in _REMOVED_METHODS:
        raise MethodIncompatibility(
            f"sp.iv(method={method!r}) was removed in StatsPAI 2.0. It was an "
            "early reconstruction of the Belloni-Chen-Chernozhukov-Hansen "
            "estimator whose penalty and selection differ from R hdm.",
            recovery_hint="Use method='rlasso' (sp.rlasso_iv), which "
            "reproduces hdm::rlassoIV.",
            alternative_functions=["sp.rlasso_iv"],
        )
    canon = _METHOD_ALIASES.get(key)
    if canon is None:
        # NB: keep the prefix "Unknown method" — older tests grep for it.
        raise ValueError(
            f"Unknown method '{method}' for sp.iv. "
            f"Choose from: {sorted(set(_METHOD_ALIASES.values()))}"
        )

    # ── 1. K-class formula path ──────────────────────────────────────
    if canon in _FORMULA_METHODS:
        if formula is None or data is None:
            raise ValueError(
                f"method='{method}' requires `formula` and `data` "
                f"(e.g. sp.iv('y ~ (d ~ z) + x', data=df, method='{method}'))."
            )
        fuller_alpha = kwargs.pop("fuller_alpha", 1.0)
        robust = kwargs.pop("robust", "nonrobust")
        cluster = kwargs.pop("cluster", None)
        absorb = kwargs.pop("absorb", None)
        vce = kwargs.pop("vce", None)
        vcov = kwargs.pop("vcov", None)
        small = kwargs.pop("small", True)

        from ..regression.iv import (
            _apply_crit_dist,
            _apply_small,
            _iv_absorb_run,
            _normalise_absorb,
        )

        absorb_terms = _normalise_absorb(absorb)
        if vce is not None or vcov is not None:
            # ``vce=`` / ``vcov=`` used to fall through ``**kwargs`` into
            # ``IVRegression.fit``, which ignored them: ``sp.iv(...,
            # vce="cr2", cluster=g)`` silently returned CR1 standard errors.
            robust, cluster, delegate = _resolve_iv_vce(
                robust, cluster, vce, vcov, canon, bool(absorb_terms)
            )
            if delegate is not None:
                from ..regression.iv import ivreg as _ivreg

                if small is not True:
                    raise MethodIncompatibility(
                        f"small=False is not available with vce={delegate!r}.",
                        recovery_hint="Use robust= / cluster= with small=False.",
                    )

                result = _ivreg(
                    formula=formula,
                    data=data,
                    cluster=cluster,
                    vce=delegate,
                    augmented_diagnostics=False,
                    **kwargs,
                )
                if augmented_diagnostics:
                    model = IVRegression(formula=formula, data=data, method=canon)
                    model.fit(robust="nonrobust", cluster=cluster)
                    _attach_augmented_diagnostics(model, result)
                return _iv_provenance(result, formula, data, canon, cluster, kwargs)
        crit_dist = kwargs.pop("crit_dist", None)
        if absorb_terms:
            result, model, _pre = _iv_absorb_run(
                formula=formula,
                data=data,
                absorb_terms=absorb_terms,
                method=canon,
                robust=robust,
                cluster=cluster,
                fuller_alpha=fuller_alpha,
                **kwargs,
            )
        else:
            model = IVRegression(
                formula=formula,
                data=data,
                method=canon,
                fuller_alpha=fuller_alpha,
            )
            result = model.fit(robust=robust, cluster=cluster, **kwargs)
        _apply_small(result, small, canon, bool(absorb_terms))
        _apply_crit_dist(result, crit_dist, small)
        if augmented_diagnostics:
            _attach_augmented_diagnostics(model, result)
        return _iv_provenance(result, formula, data, canon, cluster, kwargs)

    # ── 2. Modern JIVE variants (jive1/ujive/ijive/rjive) ────────────
    if canon in {"jive1", "ujive", "ijive", "rjive"}:
        y_, endog_, instruments_, exog_ = _resolve_iv_args(
            formula,
            data,
            kwargs,
            allow_formula=True,
        )
        fn = {"jive1": jive1, "ujive": ujive, "ijive": ijive, "rjive": rjive}[canon]
        return fn(
            y=y_,
            endog=endog_,
            instruments=instruments_,
            exog=exog_,
            data=data,
            **kwargs,
        )

    # ── 3. Many-weak inference ───────────────────────────────────────
    if canon == "jive_mw":
        return jive_mw(data=data, **kwargs)
    if canon == "many_weak_ar":
        return many_weak_ar(data=data, **kwargs)

    # ── 4. Lasso family ──────────────────────────────────────────────
    if canon == "lasso":
        # ``lasso_iv`` takes native ``x_endog``/``z``/``x_exog`` lists, not a
        # Patsy-style formula. Accept the dispatcher's canonical
        # ``endog``/``instruments``/``exog`` aliases, and translate a
        # ``formula`` into those names here (forwarding ``formula=`` verbatim
        # would raise ``TypeError: unexpected keyword argument 'formula'``).
        _rename(kwargs, {"endog": "x_endog", "instruments": "z", "exog": "x_exog"})
        if formula is not None and data is not None and "x_endog" not in kwargs:
            y_, endog_, instruments_, exog_ = _formula_to_parts(formula, data)
            kwargs.setdefault("y", y_)
            kwargs["x_endog"] = endog_
            kwargs["z"] = instruments_
            if exog_:
                kwargs.setdefault("x_exog", exog_)
        if data is not None:
            kwargs.setdefault("data", data)
        return lasso_iv(**kwargs)
    if canon == "rlasso":
        # Faithful hdm::rlassoIV port. Map the dispatcher's canonical
        # ``endog``/``instruments``/``exog`` onto rlasso_iv's
        # ``d``/``z``/``x``; ``d`` is a single endogenous regressor.
        from ..rlasso import rlasso_iv

        _rename(kwargs, {"endog": "d", "instruments": "z", "exog": "x"})
        if formula is not None and data is not None and "d" not in kwargs:
            y_, endog_, instruments_, exog_ = _formula_to_parts(formula, data)
            kwargs.setdefault("y", y_)
            kwargs["d"] = endog_
            kwargs["z"] = instruments_
            if exog_:
                kwargs.setdefault("x", exog_)
        _unwrap_singleton_str(kwargs, "d")
        # Ergonomic default: with no controls, do instrument selection only
        # (the canonical BCH eminent-domain use); with controls, hdm's
        # double-selection default applies.
        if kwargs.get("x") is None and "select_X" not in kwargs:
            kwargs["select_X"] = False
        if data is not None:
            kwargs.setdefault("data", data)
        return rlasso_iv(**kwargs)

    # ── 5. ML / nonparametric ────────────────────────────────────────
    if canon == "kernel":
        # kernel_iv uses singular ``treat``/``instrument``; the instrument
        # is one column or a list of them.
        _rename(
            kwargs,
            {"endog": "treat", "treatment": "treat", "instruments": "instrument"},
        )
        if isinstance(kwargs.get("instrument"), tuple):
            kwargs["instrument"] = list(kwargs["instrument"])
        return kernel_iv(data=data, **kwargs)
    if canon == "npiv":
        return npiv(data=data, **kwargs)
    if canon == "ivdml":
        # ivdml uses ``treat`` for endog and ``covariates`` for exog.
        _rename(kwargs, {"endog": "treat", "treatment": "treat", "exog": "covariates"})
        return ivdml(data=data, **kwargs)
    if canon == "deepiv":
        deepiv_fn = globals().get("deepiv")
        if deepiv_fn is None:
            deepiv_fn = _load_optional_exports("deepiv")["deepiv"]
        if deepiv_fn is None:
            raise ImportError(
                "method='deepiv' requires the optional deepiv extras. "
                "Install with: pip install 'statspai[deepiv]'."
            )
        return deepiv_fn(data=data, **kwargs)

    # ── 6. Bayesian ──────────────────────────────────────────────────
    if canon == "bayes":
        return bayesian_iv(data=data, **kwargs)

    # ── 7. LATE / MTE ────────────────────────────────────────────────
    if canon == "continuous_late":
        _rename(
            kwargs,
            {"endog": "treat", "treatment": "treat", "instruments": "instrument"},
        )
        _unwrap_singleton_str(kwargs, "instrument")
        return continuous_iv_late(data=data, **kwargs)
    if canon == "mte":
        # mte's signature uses ``treat`` for endog.
        _rename(kwargs, {"endog": "treat"})
        return mte(data=data, **kwargs)
    if canon == "ivmte_bounds":
        _rename(kwargs, {"endog": "treat"})
        return ivmte_bounds(data=data, **kwargs)

    # ── 8. Quantile IV ───────────────────────────────────────────────
    if canon == "ivqreg":
        from ..regression.iv_quantile import ivqreg as _ivqreg

        # ``ivqreg`` takes column names, not a formula: translate
        # ``"y ~ (d ~ z) + x"`` into them (forwarding ``formula=`` raised
        # TypeError on every call). Explicit y / endog / instruments win.
        if formula is not None and data is not None:
            y_, endog_, instruments_, exog_ = _formula_to_parts(formula, data)
            kwargs.setdefault("y", y_)
            kwargs.setdefault("endog", endog_)
            kwargs.setdefault("instruments", instruments_)
            if exog_:
                kwargs.setdefault("exog", exog_)
        return _ivqreg(data=data, **kwargs)

    # ── 9. Plausibly exogenous sensitivity ───────────────────────────
    if canon == "plausibly_exog_uci":
        return plausibly_exogenous_uci(data=data, **kwargs)
    if canon == "plausibly_exog_ltz":
        return plausibly_exogenous_ltz(data=data, **kwargs)

    # ── 10. Shift-share ──────────────────────────────────────────────
    if canon == "shift_share":
        bartik_fn = globals().get("bartik")
        if bartik_fn is None:
            bartik_fn = _load_optional_exports("bartik")["bartik"]
        if bartik_fn is None:
            raise ImportError(
                "method='shift_share' requires sp.bartik. "
                "Check that the bartik subpackage is installed correctly."
            )
        return bartik_fn(data=data, **kwargs)

    raise AssertionError(  # pragma: no cover
        f"Unreachable dispatcher branch: canonical='{canon}'."
    )


# Public alias — ``sp.iv.fit`` and ``sp.iv(...)`` route to the same
# underlying dispatcher.  ``fit`` predates the callable-module trick.
def fit(
    formula: Optional[str] = None,
    data: Any = None,
    *,
    method: str = "2sls",
    augmented_diagnostics: bool = True,
    **kwargs: Any,
) -> Any:
    """Alias for :func:`_dispatch`.  See ``sp.iv.__doc__`` for usage."""
    return _dispatch(
        formula=formula,
        data=data,
        method=method,
        augmented_diagnostics=augmented_diagnostics,
        **kwargs,
    )


# ─── Helpers ────────────────────────────────────────────────────────────


#: Covariance requests the k-class fit computes itself (after the shared
#: Stata grammar has been applied); anything else needs the ``ivreg`` paths.
_KCLASS_VCE = frozenset(
    {"nonrobust", "robust", "hc0", "hc1", "hc2", "hc3", "hac", "cluster", "white"}
)


def _resolve_iv_vce(
    robust: Any,
    cluster: Any,
    vce: Any,
    vcov: Any,
    canon: str,
    absorbed: bool,
) -> tuple[Any, Any, Optional[str]]:
    """Fold ``vce=`` / ``vcov=`` into the k-class fit's ``robust`` / ``cluster``.

    Returns ``(robust, cluster, delegate)``. ``delegate`` is the ``vce``
    value to hand to :func:`statspai.regression.iv.ivreg` when the request
    is one only that path computes (CR2/CR3, wild cluster bootstrap,
    Conley, jackknife); it is ``None`` when the k-class fit handles the
    request. A request neither path supports for this ``method`` raises
    rather than returning some other standard error.
    """
    from ..core._vcov_spec import normalize_vcov

    if vcov is not None:
        _robust, cluster, _vce = normalize_vcov(
            vcov=vcov, robust=robust, cluster=cluster, vce=vce, function="iv"
        )
        if _vce is not None:
            vce = _vce
        elif _robust is not None:
            robust = _robust
    if vce is None:
        return robust, cluster, None
    if (
        robust not in (None, "nonrobust", False)
        and str(robust).lower() != str(vce).lower()
    ):
        raise MethodIncompatibility(
            f"iv: robust={robust!r} and vce={vce!r} request different standard errors.",
            recovery_hint="Pass one of robust= or vce=.",
            diagnostics={"robust": repr(robust), "vce": repr(vce)},
        )
    head = str(vce).strip().lower()
    head = head[4:-1] if head.startswith("vce(") and head.endswith(")") else head
    first = head.split()[0] if head.split() else head
    if first in _KCLASS_VCE:
        return vce, cluster, None
    if canon == "2sls" and not absorbed:
        return "nonrobust", cluster, vce
    raise MethodIncompatibility(
        f"iv: vce={vce!r} is implemented for method='2sls' without absorb=, "
        f"not for method={canon!r}"
        + (" with absorbed fixed effects." if absorbed else "."),
        recovery_hint=(
            "Use vce in {'nonrobust', 'robust', 'hc0'-'hc3', 'cluster'} for this "
            "method, or fit method='2sls' without absorb=."
        ),
        diagnostics={"vce": repr(vce), "method": canon, "absorb": absorbed},
    )


def _rename(kwargs: Dict[str, Any], mapping: Dict[str, str]) -> None:
    """Translate alias kwargs to the underlying estimator's expected names.

    For each ``alias -> target`` pair: if ``alias`` is in ``kwargs`` and
    ``target`` is not, pop ``alias`` and set ``target``.  Raises if both
    are present (ambiguous).  Mutates ``kwargs`` in place.
    """
    for alias, target in mapping.items():
        if alias in kwargs:
            if target in kwargs:
                raise TypeError(
                    f"Got both '{alias}' and '{target}' — pick one. "
                    f"For this method '{target}' is the canonical name."
                )
            kwargs[target] = kwargs.pop(alias)


def _unwrap_singleton_str(kwargs: Dict[str, Any], key: str) -> None:
    """Unwrap a singleton list/tuple under ``key`` to a bare string.

    Some submethods (continuous_iv_late) take a single
    ``instrument`` column name, not a list — but the dispatcher's unified
    contract uses ``instruments=[...]``.  Translate when there's exactly
    one element; raise a clear error if the user passed multiple to a
    method that only supports one.
    """
    val = kwargs.get(key)
    if isinstance(val, (list, tuple)):
        if len(val) == 1:
            kwargs[key] = val[0]
        elif len(val) > 1:
            raise ValueError(
                f"This method takes a single '{key}' column, got "
                f"{len(val)}: {list(val)}.  Pick one or use a different "
                f"method (e.g. method='2sls' supports multiple)."
            )


def _resolve_iv_args(
    formula: Optional[str],
    data: Any,
    kwargs: Dict[str, Any],
    *,
    allow_formula: bool,
) -> tuple[Any, Any, Any, Any]:
    """Pop ``y/endog/instruments/exog`` from kwargs, falling back to the
    formula parser.  Used by methods that take explicit arrays/columns
    rather than a Patsy-style formula.

    Modifies ``kwargs`` in place to remove the consumed names.
    """
    y_ = kwargs.pop("y", None)
    endog_ = kwargs.pop("endog", None)
    instruments_ = kwargs.pop("instruments", None)
    exog_ = kwargs.pop("exog", None)
    if y_ is None or endog_ is None or instruments_ is None:
        if allow_formula and formula is not None and data is not None:
            y_, endog_, instruments_, exog_ = _formula_to_parts(formula, data)
        else:
            raise ValueError(
                "This IV method needs explicit `y`, `endog`, `instruments` "
                "(and optional `exog`) kwargs."
            )
    return y_, endog_, instruments_, exog_


def _formula_to_parts(formula: str, data: Any) -> tuple[Any, Any, Any, Any]:
    from ..core.utils import parse_formula, refuse_bar_block
    from ..regression.iv import IV_BAR_HINT, _two_part_to_block_formula

    # R's two-part form "y ~ regressors | instruments" stays legal
    formula = _two_part_to_block_formula(formula)
    refuse_bar_block(formula, "sp.iv", IV_BAR_HINT)
    parsed = parse_formula(formula)
    return (
        parsed["dependent"],
        parsed["endogenous"],
        parsed["instruments"],
        parsed.get("exogenous") or None,
    )


def _rank_test_cov_spec(model: Any, result: Any) -> Any:
    """(cov_type, cluster_values) for the Kleibergen-Paap rank test.

    Mirrors the fitted model's own vcov choice so the reported rk
    statistics are the ones ``ivreg2`` prints for that specification.
    Returns ``cluster_values`` as an ``(n, d)`` array for multiway
    clustering, or ``None``.
    """
    info = result.model_info or {}
    cluster_spec = info.get("cluster")
    if cluster_spec is not None:
        names = [cluster_spec] if isinstance(cluster_spec, str) else list(cluster_spec)
        for src in (getattr(model, "_clean_data", None), getattr(model, "data", None)):
            if src is None:
                continue
            cols = list(getattr(src, "columns", []))
            if all(nm in cols for nm in names):
                return "cluster", src.loc[:, names].to_numpy()
        return "robust", None
    robust = str(info.get("robust", "nonrobust")).lower()
    if robust in ("nonrobust", "none", "false"):
        return "nonrobust", None
    if robust == "hac" and info.get("hac_lags") is not None:
        return "hac", None
    return "robust", None


def _mark_exact_first_stage(model: Any, result: Any) -> None:
    """Report the rank and effective F as ``inf`` after an exact first stage.

    ``regression/iv._first_stage_diagnostics`` flags a first stage whose
    residual sum of squares is rounding (and warns); it reports that F as
    ``inf``. The KP rk Wald F and the effective F of the same single
    endogenous regressor are then ratios of rounding as well (1e33 on a
    dummy instrument), so they are reported as ``inf`` too.
    """
    names = list(getattr(model, "_endog_names", None) or [])
    if len(names) != 1:
        return
    fs = result.diagnostics.get(f"First-stage F ({names[0]})")
    if fs is None or not np.isposinf(fs):
        return
    for key in ("KP rk Wald F", "Olea-Pflueger effective F"):
        if key in result.diagnostics:
            result.diagnostics[key] = float("inf")


def _attach_augmented_diagnostics(model: Any, result: Any) -> None:
    """Attach KP rk, SW per-endog F, MOP effective F on top of the standard
    EconometricResults.diagnostics dict.  A failure is recorded under the
    ``augmented_diagnostics_error`` key and announced with a
    ``StatsPAIWarning`` naming the diagnostics that are absent — augmenting
    is *additive* and must never break a successful fit.
    """
    try:
        D = model.X_endog
        Z = model.Z
        W = model.X_exog
        # Analytic weights: the design the coefficients were estimated on,
        # every column (the constant too) times sqrt(w). Until 1.51.1 the
        # statistics below ignored the weights.
        sw = getattr(model, "_sqrt_weights", None)
        if sw is not None:
            D, Z, W = (np.asarray(a, dtype=float) * sw[:, None] for a in (D, Z, W))

        # Match the rank test's covariance to the estimator's own vcov --
        # ivreg2 reports the cluster-robust rk statistics when the fit is
        # clustered, and charges absorbed FE degrees of freedom through
        # e(sdofminus). Reporting a heteroskedasticity-only rk F next to
        # cluster-robust coefficients was overstating instrument strength
        # exactly where clustering matters most.
        cov_type, cluster_values = _rank_test_cov_spec(model, result)
        _cl = (result.model_info or {}).get("cluster")
        cluster_names_for_of = (
            [_cl] if isinstance(_cl, str) else list(_cl) if _cl else []
        )
        # The effective F should describe the same specification as the
        # coefficients next to it: classical when the fit is i.i.d.,
        # HC1 when robust, cluster-robust when clustered. With a single
        # instrument it then coincides with the KP rk Wald F, which is
        # exactly the cross-check a reader expects to hold.
        _of_vcov = "classic" if cov_type == "nonrobust" else "HC1"
        # Only strip the leading column when it really is the intercept.
        # Under absorb= the FE block spans the constant and X_exog carries
        # no intercept, so the old unconditional ``W[:, 1:]`` silently
        # dropped a genuine control from the reduced form.
        # With weights that column is sqrt(w) and stays among the controls.
        has_const = sw is None and W.shape[1] >= 1 and np.allclose(W[:, 0], 1.0)
        exog_rf = W[:, 1:] if has_const else W
        if exog_rf.shape[1] == 0:
            exog_rf = None
        # On a large design partial the exogenous regressors out once, for
        # the rank statistics and the effective F alike; their count is then
        # charged to the degrees of freedom by hand.
        n_partialled = 0
        if W.shape[1] and D.shape[0] * (W.shape[1] + Z.shape[1]) ** 2 >= _LARGE:
            n_partialled = W.shape[1]
            D_rf, Z_rf = _residualize(D, W), _residualize(Z, W)
            exog_rf, add_const = None, False
        else:
            D_rf, Z_rf, add_const = D, Z, has_const
        kp = kleibergen_paap_rk(
            endog=D_rf,
            instruments=Z_rf,
            exog=exog_rf,
            add_const=add_const,
            cov_type=cov_type,
            cluster=cluster_values,
            n_absorbed=n_partialled
            + int((result.model_info or {}).get("fe_dof_charged", 0) or 0),
            # robust='hac': the rk statistics take the fit's kernel and
            # lags, as ivreg2 ..., robust bw() prints them
            hac_lags=(result.model_info or {}).get("hac_lags"),
            hac_kernel=(result.model_info or {}).get("hac_kernel") or "bartlett",
        )
        if cov_type == "hac":
            # the SW conditional F below has no HAC form: it stays
            # heteroskedasticity-robust and is labelled so
            cov_type = "robust"
        result.diagnostics["KP rk cov type"] = kp.cov_type
        result.diagnostics["KP rk LM"] = kp.rk_lm
        result.diagnostics["KP rk LM p-value"] = kp.rk_lm_pvalue
        result.diagnostics["KP rk Wald F"] = kp.rk_f

        if D.shape[1] >= 2:
            from ..panel._hdfe_iv import _partial
            from ..panel._iv_sw import sw_first_stage

            # ivreg2's SW first stage: the fit's own variance (as for the rk
            # statistics above) and the absorbed fixed effects charged to the
            # residual degrees of freedom. Until 2026-10-28 the classical F
            # was reported next to robust / clustered coefficients, and under
            # absorb= its denominator ignored the fixed effects (13% off
            # ivreghdfe). Multiway clustering has no reference here and
            # keeps the classical F, labelled as such.
            one_way = cluster_values is None or cluster_values.shape[1] == 1
            robust_sw = cov_type != "nonrobust" and one_way
            if robust_sw:
                sw_cov = cov_type
            elif cov_type != "nonrobust":
                sw_cov = "nonrobust (multiway clustering not supported)"
            else:
                sw_cov = "nonrobust"
            names = list(getattr(model, "_endog_names", None) or []) or [
                f"endog{j}" for j in range(D.shape[1])
            ]
            sw = sw_first_stage(
                D_rf if n_partialled else _partial(np.asarray(D, dtype=float), W),
                Z_rf if n_partialled else _partial(np.asarray(Z, dtype=float), W),
                names,
                groups=(
                    cluster_values[:, 0]
                    if robust_sw and cluster_values is not None
                    else None
                ),
                robust=robust_sw,
                n_obs=D.shape[0],
                n_instruments_total=Z.shape[1] + W.shape[1],
                sdof=int((result.model_info or {}).get("fe_dof_charged", 0) or 0),
            )
            result.diagnostics["SW conditional F cov type"] = sw_cov
            for name in names:
                result.diagnostics[f"SW conditional F ({name})"] = sw[name]["sw_F"]

        # Olea-Pflueger effective F (single-endogenous case only).
        absorb_ctx = getattr(model, "_absorb_context", None)
        if D.shape[1] == 1 and (
            absorb_ctx is not None or getattr(model, "data", None) is not None
        ):
            try:
                if sw is not None or (n_partialled and absorb_ctx is None):
                    from ..diagnostics.weak_iv import _effective_f

                    ep = _effective_f(
                        D_rf[:, 0],
                        Z_rf,
                        W[:, :0] if n_partialled else W,
                        (
                            pd.DataFrame(cluster_values)
                            if cluster_values is not None
                            else None
                        ),
                        _of_vcov,
                        n_partialled
                        + int((result.model_info or {}).get("fe_dof_charged", 0) or 0),
                    )
                elif absorb_ctx is not None:
                    # Absorbed fits: re-run on the source frame so the
                    # effective F describes the same residualised design,
                    # with the same FE absorption and clustering.
                    ep = effective_f_test(
                        data=absorb_ctx["data"],
                        endog=absorb_ctx["endog"][0],
                        instruments=list(absorb_ctx["instruments"]),
                        exog=list(absorb_ctx["exog"]) or None,
                        absorb=list(absorb_ctx["absorb"]),
                        cluster=list(absorb_ctx["cluster"]) or None,
                        vcov=_of_vcov,
                    )
                else:
                    ep = effective_f_test(
                        data=getattr(model, "_clean_data", model.data),
                        endog=model._endog_names[0],
                        instruments=list(model._instrument_names),
                        exog=[e for e in model._exog_names if e != "Intercept"] or None,
                        cluster=(
                            list(cluster_names_for_of) if cluster_names_for_of else None
                        ),
                        vcov=_of_vcov,
                    )
                if isinstance(ep, dict):
                    stat = (
                        ep.get("F_eff") or ep.get("statistic") or ep.get("effective_F")
                    )
                else:
                    stat = getattr(ep, "F_eff", None) or getattr(ep, "statistic", None)
                if stat is not None:
                    result.diagnostics["Olea-Pflueger effective F"] = float(stat)
            except Exception as e:
                result.diagnostics["OP effective F error"] = str(e)
        if D.shape[1] == 1:
            _mark_exact_first_stage(model, result)
    except Exception as e:  # never crash the estimator, but say so
        result.diagnostics["augmented_diagnostics_error"] = str(e)
        import warnings

        from ..exceptions import StatsPAIWarning

        wanted = ["KP rk LM", "KP rk Wald F"]
        if getattr(model, "X_endog", np.empty((0, 1))).shape[1] >= 2:
            wanted.append("SW conditional F")
        else:
            wanted.append("Olea-Pflueger effective F")
        absent = [
            k for k in wanted if not any(d.startswith(k) for d in result.diagnostics)
        ]
        warnings.warn(
            "iv: the fit is returned, but these weak-identification "
            f"diagnostics could not be computed: {', '.join(absent)}. "
            f"Reason: {e} (also in "
            "diagnostics['augmented_diagnostics_error']).",
            StatsPAIWarning,
            stacklevel=4,
        )


def __getattr__(name: str) -> Any:
    """Lazily expose optional IV sub-families.

    This keeps ``sp.iv.bartik`` / ``sp.iv.deepiv`` working without forcing the
    parent ``statspai`` package to import those subpackages during bootstrap.
    """
    for group, (_, names) in _OPTIONAL_IV_EXPORTS.items():
        if name in names:
            return _load_optional_exports(group)[name]
    message = f"module {__name__!r} has no attribute {name!r}"
    if name in ("bch_post_lasso_iv", "PostLassoResult"):
        message += "; it was removed in 2.0, use sp.rlasso_iv"
    raise AttributeError(message)


# ═══════════════════════════════════════════════════════════════════════
#  Make the subpackage callable so ``sp.iv(...)`` works
# ═══════════════════════════════════════════════════════════════════════
#
# Without this, ``sp.iv`` resolves to a plain module — every callsite in
# the registry, agent summaries, MCP server docs, replication examples and
# `question/question.py:505` raises ``TypeError: 'module' object is not
# callable``.  PEP 562 lets us swap the module's class for one that defines
# ``__call__`` — Python's attribute lookup still finds submodules, members
# and ``__all__`` exactly as before.


class _CallableIVModule(ModuleType):
    """A ModuleType subclass that delegates calls to :func:`_dispatch`."""

    def __call__(self, *args: Any, **kwargs: Any) -> Any:  # noqa: D401
        return _dispatch(*args, **kwargs)


# Swap the live module's class.  Any reference to ``statspai.iv`` taken
# before this line still works — Python attribute lookups go through the
# instance's ``__class__`` at access time, not at import time.
sys.modules[__name__].__class__ = _CallableIVModule
# ``inspect.signature(sp.iv)`` / ``help(sp.iv)`` would otherwise report
# ``(*args, **kwargs)``; expose the dispatcher's real parameters.
sys.modules[__name__].__signature__ = _inspect.signature(_dispatch)


__all__ = [
    # callable + alias
    "fit",
    "zero_first_stage",
    "ZeroFirstStageResult",
    "expected_instrument",
    "ExpectedInstrumentResult",
    # core estimators
    "iv",
    "ivreg",
    "IVRegression",
    "liml",
    "jive_legacy",
    "lasso_iv",
    # JIVE variants
    "jive1",
    "ujive",
    "ijive",
    "rjive",
    "JIVEResult",
    # weak-ID diagnostics
    "kleibergen_paap_rk",
    "sanderson_windmeijer",
    "conditional_lr_test",
    "anderson_rubin_test",
    "effective_f_test",
    "tF_critical_value",
    "KleibergenPaapResult",
    "SandersonWindmeijerResult",
    "CLRResult",
    # plausibly exogenous
    "plausibly_exogenous_uci",
    "plausibly_exogenous_ltz",
    "PlausiblyExogenousResult",
    # MTE / IVMTE
    "mte",
    "MTEResult",
    "ivmte_bounds",
    "IVMTEBounds",
    # Post-Lasso BCH
    "bch_lambda",
    "bch_selected",
    # Weak-IV-robust confidence sets
    "anderson_rubin_ci",
    "conditional_lr_ci",
    "k_test_ci",
    "WeakIVConfidenceSet",
    # Bayesian IV
    "bayesian_iv",
    "BayesianIVResult",
    # NPIV
    "npiv",
    "NPIVResult",
    # Many-weak
    "jive_mw",
    "many_weak_ar",
    "ManyWeakIVResult",
    # Kernel IV with uniform inference (Lob et al. 2025)
    "kernel_iv",
    "KernelIVResult",
    # Continuous-instrument LATE (Xie et al. 2025)
    "continuous_iv_late",
    "ContinuousLATEResult",
    "ivdml",
    "IVDMLResult",
    # Modern reporting bundle
    "iv_diag",
    "iv_compare",
    "IVDiagResult",
    "c_statistic",
    "CStatisticResult",
    "iv_redundancy",
    "IVRedundancyResult",
    "pagan_hall",
    "PaganHallResult",
    "cumby_huizinga",
    "CumbyHuizingaResult",
    # re-exports
    "bartik",
    "shift_share_se",
    "BartikIV",
    "ssaggregate",
    "deepiv",
    "DeepIV",
]
