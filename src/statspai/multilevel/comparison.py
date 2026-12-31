"""
Model-comparison helpers for mixed-effects models.

``lrtest`` performs a likelihood-ratio test between two nested fits of
``mixed()`` / ``meglm()``.  When the difference lies purely in the
number of variance components being tested, the asymptotic reference
distribution is a mixture of chi-squareds (χ̄²) rather than a plain
χ² — we apply the Self–Liang (1987) 50/50 mixture correction
automatically for single-component boundary tests.

For *multi-component* variance boundary tests the correct reference
distribution is the Stram–Lee (1994, *Biometrics* 50: 1171) finite
mixture of χ² distributions whose weights depend on the specific
covariance parameterisation (`unstructured` adds both variances and
covariances, each with different boundary behaviour).  Implementing the
general Stram–Lee mixture requires enumerating the sub-models with
different sets of components on the boundary; we currently fall back to
a *conservative* 0.5·(χ²_{df-1} + χ²_df) tail and warn — this is at
worst anti-conservative only when the full χ²_df tail would be.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import pandas as pd

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin


@dataclass
class LRTestResult(ResultProtocolMixin):
    chi2: float
    df: float
    p_value: float
    boundary_corrected: bool
    restricted_logL: float
    full_logL: float

    def summary(self) -> str:
        tag = " (χ̄² boundary-corrected)" if self.boundary_corrected else ""
        return (
            f"LR test{tag}: chi² = {self.chi2:.4f}, df = {self.df:.1f}, "
            f"p-value = {self.p_value:.4g}"
        )

    def __float__(self) -> float:
        return float(self.chi2)


def _n_free_params(result: Any) -> int:
    """Guess the total number of free parameters of a mixed-model fit."""
    if hasattr(result, "n_params"):
        return int(result.n_params)
    # Fallback for MEGLMResult / generic objects.
    npars = getattr(result, "_n_total_params", None)
    if npars is not None:
        return int(npars)
    return int(len(result.params)) + int(getattr(result, "_n_cov_params", 1))


def _n_variance_params(result: Any) -> int:
    if hasattr(result, "_n_cov_params"):
        return int(result._n_cov_params)
    return 1


def _fixed_effect_names(result: Any) -> list:
    fe = getattr(result, "fixed_effects", None)
    if fe is None:
        return []
    if isinstance(fe, pd.Series):
        return list(fe.index)
    return list(fe)


_LOGLIK_KEYS = {"ll", "llf", "loglik", "loglikelihood"}


def _stored_loglik(result: Any) -> "float | None":
    """Log-likelihood of a maximum-likelihood fit that keeps it in
    ``model_info`` or ``diagnostics`` (``sp.logit``, ``sp.probit``,
    ``sp.poisson``, ``sp.tobit``, ``sp.glm``, ...)."""
    for store in ("model_info", "diagnostics"):
        entries = getattr(result, store, None)
        if not isinstance(entries, dict):
            continue
        for key, value in entries.items():
            normal = "".join(ch for ch in str(key).lower() if ch.isalnum())
            if normal in _LOGLIK_KEYS and value is not None:
                return float(value)
    return None


def _n_obs(result: Any) -> "int | None":
    for name in ("nobs", "n_obs"):
        value = getattr(result, name, None)
        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError):
                return None
    return None


def _n_estimated(result: Any, loglik: float) -> int:
    """Number of parameters the likelihood was maximised over.

    ``params`` can leave out an ancillary parameter: ``sp.nbreg`` reports
    alpha among its diagnostics, not as a coefficient. Every fit's AIC counts
    it, so the count is read back from there, ``k = (AIC + 2 logL) / 2``.
    """
    for store in ("diagnostics", "model_info"):
        entries = getattr(result, store, None)
        if not isinstance(entries, dict):
            continue
        for key, value in entries.items():
            if str(key).lower() != "aic" or value is None:
                continue
            k = 0.5 * (float(value) + 2.0 * loglik)
            if abs(k - round(k)) < 1e-6 * max(1.0, abs(loglik)) and k > 0.5:
                return int(round(k))
    return len(result.params)


_NB_KINDS = ("negative binomial", "negbin", "nbreg")


def _adds_overdispersion(kind_r: Any, kind_f: Any) -> bool:
    """Is this a Poisson fit against a negative binomial one?"""
    r, f = str(kind_r).lower(), str(kind_f).lower()
    return r.startswith("poisson") and any(tag in f for tag in _NB_KINDS)


def _lrtest_regression(
    restricted: Any,
    full: Any,
    force: bool = False,
    boundary: "bool | None" = None,
) -> LRTestResult:
    """LR test of two nested maximum-likelihood regression fits."""
    from ..exceptions import MethodIncompatibility

    ll_r, ll_f = _stored_loglik(restricted), _stored_loglik(full)
    if ll_r is None or ll_f is None:
        which = "restricted" if ll_r is None else "full"
        raise MethodIncompatibility(
            f"lrtest: the {which} model carries no log-likelihood.",
            recovery_hint=(
                "Pass two fits estimated by maximum likelihood (sp.logit, "
                "sp.probit, sp.poisson, sp.tobit, sp.glm, sp.mixed, ...). "
                "After sp.regress, use sp.test for an F test."
            ),
        )
    kind_r = (getattr(restricted, "model_info", None) or {}).get("model_type")
    kind_f = (getattr(full, "model_info", None) or {}).get("model_type")
    if kind_r != kind_f and force:
        warnings.warn(
            f"lrtest(force=True): the two fits are different models "
            f"({kind_r!r} and {kind_f!r}); the statistic is a valid likelihood "
            "ratio only if the restricted model is a special case of the "
            "full one (Stata: lrtest, force).",
            UserWarning,
            stacklevel=3,
        )
    elif kind_r != kind_f:
        raise MethodIncompatibility(
            f"lrtest: the two fits are different models ({kind_r!r} and "
            f"{kind_f!r}); their log-likelihoods are not comparable here.",
            recovery_hint="Fit both models with the same estimator, or pass "
            "force=True if the restricted model is nested in the full one "
            "(Stata: lrtest, force).",
        )
    n_r, n_f = _n_obs(restricted), _n_obs(full)
    if n_r is not None and n_f is not None and n_r != n_f:
        raise MethodIncompatibility(
            f"lrtest: the models were fitted on different samples "
            f"({n_r} and {n_f} observations), so the statistic is not a "
            "likelihood ratio.",
            recovery_hint=(
                "Refit the restricted model on the rows the full model "
                "uses, for example after dropping rows with missing values "
                "in any variable of the full model."
            ),
        )
    k_f, k_r = _n_estimated(full, ll_f), _n_estimated(restricted, ll_r)
    df = k_f - k_r
    if df <= 0:
        raise MethodIncompatibility(
            "lrtest: the full model has no more parameters than the "
            f"restricted one ({k_f} and {k_r}).",
            recovery_hint="Pass the restricted model first, the full second.",
        )
    chi2 = 2.0 * (ll_f - ll_r)
    if chi2 < -1e-6 * max(1.0, abs(ll_f)):
        raise MethodIncompatibility(
            "lrtest: the restricted model has the higher log-likelihood "
            f"({ll_r:.6f} against {ll_f:.6f}); the models are not nested, "
            "or one of them did not converge.",
            recovery_hint="Check that every regressor of the restricted "
            "model is in the full model.",
        )
    chi2 = max(chi2, 0.0)
    p_value = float(stats.chi2.sf(chi2, df))
    if boundary:
        if not _adds_overdispersion(kind_r, kind_f):
            raise MethodIncompatibility(
                "lrtest: boundary=True applies when the restriction puts one "
                "parameter on the edge of its range (a variance component, or "
                "alpha = 0 in a negative binomial model); restrictions on "
                "regression coefficients are not of that kind.",
                recovery_hint="Drop boundary=True.",
            )
        # alpha >= 0 under the null alpha = 0: an even mixture of chi2(df - 1)
        # and chi2(df), chibar2(01) when alpha is the only restriction.
        lower = float(stats.chi2.sf(chi2, df - 1)) if df > 1 else float(chi2 <= 0)
        p_value = 0.5 * (lower + p_value)
    return LRTestResult(
        chi2=chi2,
        df=float(df),
        p_value=p_value,
        boundary_corrected=bool(boundary),
        restricted_logL=ll_r,
        full_logL=ll_f,
    )


def _same_terms(a: Any, b: Any) -> bool:
    """Do two fits have the same fixed effects (``Intercept`` == ``_cons``)?"""

    def norm(names: Any) -> set:
        return {"_cons" if str(n) in ("Intercept", "const") else str(n) for n in names}

    return norm(a.params.index) == norm(b.params.index)


def _lrtest_linear_vs_mixed(
    restricted: Any, full: Any, boundary: "bool | None"
) -> LRTestResult:
    """LR test of a linear regression against an ``sp.mixed`` fit.

    The null is that every random-effect variance is zero, so the
    restricted model is the linear regression with the same fixed effects
    on the same rows.  ``sp.mixed`` has already computed this statistic on
    its own basis -- ML against the OLS likelihood, REML against the OLS
    restricted likelihood -- exactly as Stata ``mixed`` reports "LR test vs.
    linear model"; it is used once the regression is checked to be that
    restricted model.
    """
    from ..exceptions import MethodIncompatibility

    lr = getattr(full, "_lr_test", None)
    kind = (getattr(restricted, "model_info", None) or {}).get("model_type")
    if kind != "OLS":
        raise MethodIncompatibility(
            "lrtest: a mixed model can be tested here only against the linear "
            f"regression with the same fixed effects (sp.regress); got {kind!r}.",
            recovery_hint="Pass sp.regress(<same formula>) as the restricted "
            "model, or compare two sp.mixed / sp.meglm fits.",
        )
    if getattr(full, "_vce", "oim") != "oim" or lr is None:
        raise MethodIncompatibility(
            "lrtest: the mixed fit was estimated with vce='robust' / 'cluster' "
            "(a pseudolikelihood) or stores no LR test vs. the linear model.",
            recovery_hint="Refit the mixed model with vce='oim'.",
        )
    if not _same_terms(restricted, full):
        raise MethodIncompatibility(
            "lrtest: the regression and the mixed model have different fixed "
            f"effects ({list(restricted.params.index)} and "
            f"{list(full.params.index)}); the regression is not the mixed "
            "model with its random effects removed.",
            recovery_hint="Use the same regressors in both models.",
        )
    n_r, n_f = _n_obs(restricted), _n_obs(full)
    if n_r is not None and n_f is not None and n_r != n_f:
        raise MethodIncompatibility(
            f"lrtest: the models were fitted on different samples ({n_r} and "
            f"{n_f} observations), so the statistic is not a likelihood ratio.",
            recovery_hint="Fit both on the same rows.",
        )
    chi2 = float(lr["chi2"])
    ll_f = float(full.log_likelihood)
    ll_r = ll_f - 0.5 * chi2
    if lr.get("basis") == "ml":
        ll_reg = _stored_loglik(restricted)
        if ll_reg is not None and abs(ll_reg - ll_r) > 1e-6 * max(1.0, abs(ll_reg)):
            raise MethodIncompatibility(
                "lrtest: the regression's log-likelihood "
                f"({ll_reg:.6f}) is not that of OLS on the mixed model's rows "
                f"({ll_r:.6f}); the two fits do not share their sample or "
                "weights.",
                recovery_hint="Fit both on the same rows, without weights.",
            )
    k_cov = int(round(float(lr["df"])))
    if boundary is None:
        boundary = True
    if boundary:
        # chibar2(01) for one variance parameter; chi2(k) for more, which
        # Stata calls conservative -- the statistic sp.mixed reports.
        df = float(k_cov)
        p = float(lr["p"])
    else:
        # Naive chi2 with one degree of freedom per random-effect
        # covariance parameter: the regression's residual variance is the
        # mixed model's, so only the k_cov variance components are
        # restricted.  This is Stata ``lrtest ri .`` against the null
        # model fitted by ``mixed y x`` (ML or REML).  Stata ``lrtest ri
        # ols, force`` against ``regress`` reports k_cov + 1 because
        # ``regress`` leaves the residual variance out of e(rank); that
        # count is a bookkeeping artefact, not a restriction.
        df = float(k_cov)
        p = float(stats.chi2.sf(chi2, df)) if chi2 > 0 else 1.0
    return LRTestResult(
        chi2=chi2,
        df=df,
        p_value=p,
        boundary_corrected=bool(boundary),
        restricted_logL=ll_r,
        full_logL=ll_f,
    )


def _is_mixed_like(fit: Any) -> bool:
    """A fit that carries its own ``log_likelihood`` (mixed / GLMM models
    and the other non-regression results), as opposed to a regression
    result, whose ``log_likelihood`` property reads its diagnostics."""
    from ..core.results import EconometricResults
    from ..regression._limited_dep_result import LimitedDepResult

    if isinstance(fit, (EconometricResults, LimitedDepResult)):
        return False
    return hasattr(fit, "log_likelihood")


def lrtest(
    restricted: Any,
    full: Any,
    boundary: "bool | None" = None,
    force: bool = False,
) -> LRTestResult:
    """
    Likelihood-ratio test comparing a *restricted* and a *full* model.

    Parameters
    ----------
    restricted, full
        Two fitted models.  ``full`` should strictly nest ``restricted``
        — i.e. the parameter space of the restricted model is a subset
        of the full model's. Mixed models (``sp.mixed``, ``sp.meglm``)
        and the maximum-likelihood regressions (``sp.logit``,
        ``sp.probit``, ``sp.poisson``, ``sp.nbreg``, ``sp.tobit``,
        ``sp.glm``, ...) are accepted; for the second group the statistic
        is ``2 (logL_full - logL_restricted)``, chi-squared with as many
        degrees of freedom as the full model has extra parameters, and
        both fits must use the same observations.  An ``sp.regress`` fit
        against an ``sp.mixed`` fit with the same fixed effects tests all
        random-effect variances at once: the statistic is the "LR test vs.
        linear model" of Stata ``mixed`` (ML or REML basis, whichever the
        mixed fit used), chibar2(01) for one variance parameter; with
        ``boundary=False`` it is referred to chi2 with one degree of
        freedom per random-effect covariance parameter (the residual
        variance is common to both models), Stata ``lrtest`` against the
        null model fitted by ``mixed``.
    boundary
        Whether to apply the χ̄² boundary correction.  When ``None``
        (default) we infer it from whether the restriction touches a
        variance component — the only parameters that live on the
        boundary of their support.  ``boundary=False`` reproduces Stata's
        ``lrtest`` and R's ``anova()`` (naive χ²(df) tail; Stata prints a
        note that the test is conservative when the null is on the
        boundary).  The degrees of freedom are the difference in the
        number of estimated parameters (Stata ``e(k)``), which counts every
        variance and covariance parameter.
    force : bool, default False
        Stata ``lrtest, force``: compare two maximum-likelihood regressions
        fitted by different estimators (e.g. ``sp.ologit`` nested in
        ``sp.mlogit``), which is refused otherwise.  A ``UserWarning`` says
        that nesting is the caller's claim; the statistic is
        ``2 (logL_full - logL_restricted)`` with degrees of freedom the
        difference in the number of estimated parameters, so ``sp.poisson``
        against ``sp.nbreg`` counts alpha.  There alpha = 0 is on the edge of
        its range: the default is the plain chi-squared tail of ``lrtest,
        force`` and ``boundary=True`` gives the ``chibar2(01)`` p-value that
        ``nbreg`` prints.  The checks on the sample and on the sign of the
        statistic still apply.

    Returns
    -------
    LRTestResult

    Raises
    ------
    ValueError
        If the two fits have different response families (e.g. one is
        binomial, the other Poisson) — their log-likelihoods are not
        comparable and a naive LR statistic is meaningless.
    ValueError
        If either fit used REML and the fixed-effect design differs
        between the two models.  REML log-likelihoods are only
        comparable across fits that share the same fixed-effect design
        matrix; always use ML for LR tests of fixed effects.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> g = np.repeat(np.arange(30), 10)
    >>> x = rng.normal(size=300)
    >>> y = 2.0 + 0.5 * x + rng.normal(0, 1.0, 30)[g] + rng.normal(0, 0.5, 300)
    >>> df = pd.DataFrame({"y": y, "x": x, "school": g})
    >>> restricted = sp.mixed(df, y="y", x_fixed=["x"], group="school",
    ...                       method="ml")
    >>> full = sp.mixed(df, y="y", x_fixed=["x"], group="school",
    ...                 x_random=["x"], method="ml")
    >>> res = sp.lrtest(restricted, full)  # test the random slope on x
    >>> bool(0.0 <= res.p_value <= 1.0)
    True
    """
    mixed_r = _is_mixed_like(restricted)
    mixed_f = _is_mixed_like(full)
    if mixed_f and not mixed_r:
        return _lrtest_linear_vs_mixed(restricted, full, boundary)
    if mixed_r and not mixed_f:
        from ..exceptions import MethodIncompatibility

        raise MethodIncompatibility(
            "lrtest: the mixed model must be the full model; pass the "
            "regression first and the mixed fit second.",
            recovery_hint="sp.lrtest(sp.regress(...), sp.mixed(..., method='ml'))",
        )
    if not (mixed_r and mixed_f):
        return _lrtest_regression(restricted, full, force=force, boundary=boundary)
    for fit in (restricted, full):
        if getattr(fit, "_vce", "oim") != "oim":
            from ..exceptions import MethodIncompatibility

            raise MethodIncompatibility(
                "lrtest: a fit with vce='robust' / 'cluster' maximises a "
                "pseudolikelihood; the LR statistic is not chi-squared "
                "(Stata's lrtest refuses such fits too).",
                recovery_hint="Refit both models with vce='oim', or use a Wald "
                "test (sp.test) on the robust fit.",
            )

    # --- 1. Family / response consistency -----------------------------
    fam_r = getattr(restricted, "family", None)
    fam_f = getattr(full, "family", None)
    if fam_r != fam_f:
        raise ValueError(
            f"cross-family LR tests are not valid: restricted is "
            f"{fam_r!r}, full is {fam_f!r}."
        )

    # --- 2. REML vs. fixed-effect restriction -------------------------
    meth_r = getattr(restricted, "_method", None)
    meth_f = getattr(full, "_method", None)
    fe_r = _fixed_effect_names(restricted)
    fe_f = _fixed_effect_names(full)
    if (meth_r == "reml" or meth_f == "reml") and fe_r != fe_f:
        raise ValueError(
            "LR tests between fits with different fixed-effect designs "
            "require ML, not REML.  Refit both models with "
            "``method='ml'`` before calling lrtest()."
        )

    from ..exceptions import MethodIncompatibility

    reml_r, reml_f = meth_r == "reml", meth_f == "reml"
    if reml_r != reml_f:
        raise MethodIncompatibility(
            "lrtest: one fit maximised the REML criterion and the other the "
            f"likelihood ({meth_r!r} and {meth_f!r}); the two are not "
            "comparable.",
            recovery_hint="Refit both with the same method= (method='ml' to "
            "test fixed effects).",
        )
    n_r, n_f = _n_obs(restricted), _n_obs(full)
    if n_r is not None and n_f is not None and n_r != n_f:
        raise MethodIncompatibility(
            f"lrtest: the models were fitted on different samples ({n_r} and "
            f"{n_f} observations), so the statistic is not a likelihood ratio.",
            recovery_hint="Refit the restricted model on the rows the full "
            "model uses (drop rows with a missing value in any variable of "
            "either model).",
        )

    ll_r = float(restricted.log_likelihood)
    ll_f = float(full.log_likelihood)
    chi2 = max(2.0 * (ll_f - ll_r), 0.0)

    k_r = _n_free_params(restricted)
    k_f = _n_free_params(full)
    df = max(k_f - k_r, 0)
    var_df = _n_variance_params(full) - _n_variance_params(restricted)

    if boundary is None:
        boundary = var_df > 0

    if boundary and df == 1:
        # Classic 50/50 mixture of χ²_0 and χ²_1 (Self–Liang 1987).
        p = 0.5 * stats.chi2.sf(chi2, 1)
    elif boundary and df >= 2:
        # Adding exactly one random effect to q existing ones under an
        # unstructured covariance adds 1 variance + q covariances (df =
        # q + 1), and the null distribution is exactly the 50:50 mixture
        # of χ²_q and χ²_{q+1} (Stram–Lee 1994) -- the formula below.  For
        # any other multi-component restriction the mixture weights depend
        # on the parameterisation; the same formula is then a conservative
        # bound, and we say so.
        q_r = len(getattr(restricted, "_random_names", []) or [])
        q_f = len(getattr(full, "_random_names", []) or [])
        exact = (
            q_f == q_r + 1
            and getattr(full, "_cov_type", None) == "unstructured"
            and df == q_f
        )
        if not exact:
            warnings.warn(
                "lrtest: multi-component boundary correction uses a "
                "conservative upper bound on the p-value; the exact "
                "Stram–Lee (1994) χ̄² mixture is not implemented for this "
                "restriction.  For critical decisions, corroborate with a "
                "parametric bootstrap.",
                RuntimeWarning,
                stacklevel=2,
            )
        p = 0.5 * (stats.chi2.sf(chi2, df - 1) + stats.chi2.sf(chi2, df))
    else:
        p = stats.chi2.sf(chi2, df) if df > 0 else 1.0

    return LRTestResult(
        chi2=chi2,
        df=float(df),
        p_value=float(p),
        boundary_corrected=bool(boundary),
        restricted_logL=ll_r,
        full_logL=ll_f,
    )


__all__ = ["lrtest", "LRTestResult"]
