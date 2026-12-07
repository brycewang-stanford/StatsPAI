"""
Front-door adjustment estimator (Pearl 1995, 2009).

Identifies ``E[Y | do(D=d)]`` when the back-door criterion is blocked by
unobserved confounding, but there exists a mediator :math:`M` that
fully transmits the effect of :math:`D` on :math:`Y`, and no
unobserved confounder affects :math:`M` directly (given :math:`D`).

Causal DAG assumed::

    U ──┬──► D ──► M ──► Y
        │             ▲
        └─────────────┘        (U unobserved)

Front-door formula::

    E[Y | do(D=d)]
        = Σ_m P(M=m | D=d) · Σ_{d'} P(D=d') · E[Y | D=d', M=m]

For a binary :math:`D` and (binary or continuous) :math:`M`, the ATE
can be written as::

    ATE = Σ_m [P(M=m|D=1) - P(M=m|D=0)] · μ(m)

where :math:`μ(m) = Σ_{d'} P(D=d') · E[Y | D=d', M=m]` is the
marginalized outcome regression.

This implementation supports:

* Binary :math:`D`.
* Continuous :math:`D` — linear two-stage front door: the slope of
  :math:`E[Y | do(D=d)]` in :math:`d` under linear mediator and outcome
  models, the product of the two regression coefficients.
* Binary :math:`M` — closed-form sums over {0,1}.
* Continuous :math:`M` — Monte Carlo integration via parametric
  conditional-mediator model (Gaussian or sampling from the empirical
  mediator-residual distribution).

Inference via nonparametric bootstrap.

References
----------
Pearl, J. (1995). "Causal diagrams for empirical research." *Biometrika*,
82(4), 669-688. [@pearl1995causal]

Pearl, J. (2009). *Causality: Models, Reasoning, and Inference*
(2nd ed.). Cambridge University Press. §3.3.

Fulcher, I.R., Shpitser, I., Marealle, S., Tchetgen Tchetgen, E.J.
(2020). "Robust inference on population indirect causal effects:
the generalized front-door criterion." *JRSS-B*, 82(1), 199-214. [@fulcher2020robust]
"""

import warnings
from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from ..core._validate import treatment_as_float as _treatment_as_float
from ..core.results import CausalResult
from ..exceptions import IdentificationFailure


def front_door(
    data: pd.DataFrame,
    y: str,
    treat: str,
    mediator: str,
    covariates: Optional[List[str]] = None,
    mediator_type: str = "auto",
    integrate_by: str = "marginal",
    n_boot: int = 500,
    n_mc: int = 200,
    alpha: float = 0.05,
    seed: Optional[int] = None,
    outcome_model: str = "by_arm",
) -> CausalResult:
    """
    Front-door ATE via Pearl's front-door formula.

    Parameters
    ----------
    data : pd.DataFrame
    y : str
        Outcome variable.
    treat : str
        Treatment. Binary (0/1) for the front-door ATE. Any other numeric
        treatment is read as continuous: the estimate is then the slope of
        ``E[Y | do(D = d)]`` in ``d`` under linear models, ``b * t`` with
        ``b`` the coefficient of D in ``M ~ D (+ X)`` and ``t`` that of M
        in ``Y ~ M + D (+ X)`` (DoWhy's ``frontdoor.two_stage_regression``;
        Stata ``regress m d`` and ``regress y m d``). ``mediator_type``,
        ``integrate_by`` and ``outcome_model`` do not apply there; the
        standard error is the bootstrap one.
    mediator : str
        Mediator that fully transmits D's effect on Y.
    covariates : list of str, optional
        Pre-treatment covariates to condition on (entered additively in
        the outcome and mediator models). **Covariates must be pre-D**;
        including post-treatment controls will re-open the back-door.
        With covariates the formula is the conditional front door,
        ``sum_x P(x) sum_m P(m | d, x) sum_d' P(d' | x) E[Y | d', m, x]``:
        the arms of the inner sum are weighted by ``P(D=d' | X)`` from a
        logit of the treatment on the covariates.
    mediator_type : {'auto', 'binary', 'continuous'}, default 'auto'
        How to model the mediator. ``'auto'`` detects binary if M takes
        only {0,1} values, else continuous.
    integrate_by : {'marginal', 'conditional'}, default 'marginal'
        How to integrate over the M-distribution when computing the
        front-door ATE (continuous M only — ignored for binary M).

        - ``'marginal'``: follows Pearl's (1995) aggregate formulation.
          For each unit's X_base row, Monte Carlo samples of M are drawn
          from the population marginal M|D=d distribution (covariate
          rows are re-sampled inside the MC). Appropriate when the
          causal estimand is population-averaged and you want variance
          that reflects the full population of baseline-covariate rows.
        - ``'conditional'``: follows Fulcher et al. (2020) generalized
          front-door. For each unit i, M-samples are drawn from the
          unit-specific conditional M|D=d,X_i distribution. Stricter
          identification (requires the mediator model to be correct
          conditional on X_i) but gives per-unit ATE contributions.

        For binary M and for problems with no covariates the two
        formulations coincide.
    n_boot : int, default 500
        Nonparametric bootstrap replications.
    n_mc : int, default 200
        Monte Carlo samples per observation for the continuous-M case.
    alpha : float, default 0.05
        Significance level.
    seed : int, optional
        Random seed.
    outcome_model : {'by_arm', 'additive'}, default 'by_arm'
        How ``E[Y | D=d', M=m, X]`` is modelled.

        - ``'by_arm'``: a separate regression of Y on M (and X) in each
          treatment arm, so the mediator's effect may differ by arm. It
          needs the mediator to vary within **each** arm; when it does
          not (say nobody untreated has ``M = 1``), ``E[Y | D=0, M=1]``
          is not estimable and the call raises
          :class:`~statspai.exceptions.IdentificationFailure`.
        - ``'additive'``: one pooled regression of Y on D, M (and X) with
          no D-by-M interaction. With a binary mediator and no covariates
          the ATE is the product of two coefficients, ``M ~ D`` times the
          M coefficient of ``Y ~ M + D`` -- the linear-model front door,
          DoWhy's ``frontdoor.two_stage_regression``. It extrapolates
          into an arm where the mediator does not vary, on the strength
          of the no-interaction assumption.

    Returns
    -------
    CausalResult
        ``estimate`` is the front-door ATE, E[Y|do(D=1)] - E[Y|do(D=0)].

    Notes
    -----
    Identification requires:

    1. No direct effect of D on Y (all effect routed through M).
    2. No unobserved confounder of the M-Y relationship.
    3. Positivity on M | D: every mediator value that occurs must occur in
       both arms. ``outcome_model='by_arm'`` checks the part of this the
       outcome regression depends on and refuses when it fails.

    Violations of (1) or (2) are **not** detected from data alone — the
    front-door criterion is a DAG assumption. Use :func:`sp.dag` with
    ``front_door_adjustment_sets()`` to verify identifiability from your
    assumed DAG before calling this estimator.

    References
    ----------
    Pearl, J. (1995). Causal diagrams for empirical research. *Biometrika*.
    Fulcher et al. (2020). Robust inference on population indirect causal
    effects: the generalized front-door criterion. *JRSS-B*. [@pearl1995causal]

    Examples
    --------
    Simulate the front-door DAG ``U -> D -> M -> Y <- U`` with an
    unobserved confounder ``U`` (true ATE is 0.69, the naive
    difference-in-means is badly biased at 1.51):

    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(7)
    >>> n = 600
    >>> u = rng.normal(size=n)                          # unobserved
    >>> d = rng.binomial(1, 1 / (1 + np.exp(-u)))       # U -> D
    >>> m = rng.binomial(1, 1 / (1 + np.exp(1 - 2*d)))  # D -> M
    >>> y = 1.5 * m + u + rng.normal(size=n)            # M -> Y, U -> Y
    >>> df = pd.DataFrame({'y': y, 'd': d, 'm': m})
    >>> result = sp.front_door(df, y='y', treat='d', mediator='m',
    ...                        n_boot=50, seed=0)
    >>> round(result.estimate, 2)  # front-door ATE, vs true 0.69
    0.84
    """
    if integrate_by not in ("marginal", "conditional"):
        raise ValueError(
            f"integrate_by must be 'marginal' or 'conditional'; "
            f"got '{integrate_by}'"
        )
    covariates = list(covariates or [])
    df = data[[y, treat, mediator] + covariates].dropna().reset_index(drop=True)
    Y = df[y].values.astype(float)
    D = _treatment_as_float(df[treat], function="front_door")
    M = df[mediator].values.astype(float)
    X = df[covariates].values.astype(float) if covariates else None
    n = len(Y)

    continuous_d = not set(np.unique(D)).issubset({0, 1})
    if continuous_d:
        if np.unique(D).size < 2:
            raise IdentificationFailure(
                "front_door: the treatment takes a single value, so it has "
                "no effect to identify.",
                recovery_hint="Check the treatment column.",
            )
        mediator_type = "continuous" if mediator_type == "auto" else mediator_type

    if mediator_type == "auto":
        mediator_type = "binary" if set(np.unique(M)).issubset({0, 1}) else "continuous"
    if mediator_type not in ("binary", "continuous"):
        raise ValueError(
            f"mediator_type must be 'binary' or 'continuous'; got '{mediator_type}'"
        )

    if outcome_model not in ("by_arm", "additive"):
        raise ValueError(
            f"outcome_model must be 'by_arm' or 'additive'; got '{outcome_model}'"
        )

    rng = np.random.default_rng(seed)

    def _point(
        Y_: np.ndarray,
        D_: np.ndarray,
        M_: np.ndarray,
        X_: Optional[np.ndarray],
    ) -> Tuple[float, int, int]:
        if continuous_d:
            return _linear_two_stage(Y_, D_, M_, X_), 0, 0
        return _front_door_ate(
            Y_, D_, M_, X_, mediator_type, n_mc, rng, integrate_by, outcome_model
        )

    point, point_logit_fallback, point_ps_fallback = _point(Y, D, M, X)

    # If the covariate-adjusted mediator logit failed on the *main* sample we
    # silently reverted to the unadjusted marginal P(M=1) — i.e. the reported
    # ATE is not the covariate-adjusted estimator the user asked for. Surface
    # it loudly (CLAUDE.md §7) rather than swallow it.
    if point_logit_fallback > 0:
        warnings.warn(
            f"Front-door: the covariate-adjusted mediator model failed to fit "
            f"on {point_logit_fallback} of the 2 treatment arms (singular / "
            f"separated design or non-convergence). The reported ATE uses the "
            f"*unadjusted* marginal P(M=1) for the affected arm(s); it is no "
            f"longer covariate-adjusted. Inspect mediator/covariate overlap.",
            RuntimeWarning,
            stacklevel=2,
        )
    if point_ps_fallback:
        warnings.warn(
            "Front-door: the logit of the treatment on the covariates failed "
            "to fit (singular / separated design or non-convergence). The "
            "reported ATE weights the arms by the marginal P(D=1) instead of "
            "P(D=1 | X); it is no longer covariate-adjusted. Inspect "
            "treatment/covariate overlap.",
            RuntimeWarning,
            stacklevel=2,
        )

    # Bootstrap — failures leave NaN, we track and warn rather than
    # silently replace with the point estimate (which would shrink SE).
    boot = np.full(n_boot, np.nan)
    n_failed = 0
    n_boot_logit_fallback = 0
    first_err: Optional[str] = None
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        try:
            boot[b], _fb, _ = _point(
                Y[idx], D[idx], M[idx], X[idx] if X is not None else None
            )
            if _fb > 0:
                n_boot_logit_fallback += 1
        except Exception as e:
            n_failed += 1
            if first_err is None:
                first_err = f"{type(e).__name__}: {e}"

    n_success = n_boot - n_failed
    if n_success < 2:
        raise RuntimeError(
            f"Front-door bootstrap failed on {n_failed}/{n_boot} replications "
            f"(only {n_success} succeeded; need ≥2 for SE). "
            f"First error: {first_err}."
        )
    if n_failed > 0:
        frac = n_failed / n_boot
        warnings.warn(
            f"Front-door: {n_failed}/{n_boot} bootstrap replications failed "
            f"({frac:.1%}). SE/CI computed over {n_success} successes. "
            f"First error: {first_err}.",
            RuntimeWarning,
            stacklevel=2,
        )

    se = float(np.nanstd(boot, ddof=1))
    z_crit = stats.norm.ppf(1 - alpha / 2)
    ci = (float(point - z_crit * se), float(point + z_crit * se))
    z = point / se if se > 0 else 0.0
    pvalue = float(2 * stats.norm.sf(abs(z)))

    # When there are no covariates (or mediator is binary), the
    # marginal and conditional formulas coincide — record both the
    # user's request and what actually ran so the audit trail is clear.
    if continuous_d:
        effective = "n/a (continuous treatment — linear two-stage product)"
    elif mediator_type == "binary":
        effective = "n/a (binary mediator — closed-form sum)"
    elif X is None:
        effective = "conditional (marginal ≡ conditional when X is empty)"
    else:
        effective = integrate_by

    model_info = {
        "estimator": "Front-door adjustment (Pearl 1995)",
        "mediator": mediator,
        "mediator_type": mediator_type,
        "integrate_by": integrate_by,
        "integrate_by_effective": effective,
        "n_boot": n_boot,
        "n_boot_failed": n_failed,
        "n_boot_success": n_success,
        "n_treated": None if continuous_d else int((D == 1).sum()),
        "n_control": None if continuous_d else int((D == 0).sum()),
        "covariates": covariates,
        "outcome_model": outcome_model,
        "mediator_model_degraded": bool(point_logit_fallback > 0),
        "mediator_model_fallback_arms": int(point_logit_fallback),
        "n_boot_mediator_fallback": int(n_boot_logit_fallback),
        "treatment_model_degraded": bool(point_ps_fallback > 0),
    }
    if n_failed > 0:
        model_info["first_bootstrap_error"] = first_err
    if mediator_type == "continuous" and not continuous_d:
        model_info["n_mc"] = n_mc
    if continuous_d:
        model_info["estimator"] = "Front-door adjustment, linear two-stage (Pearl 1995)"
        model_info["treatment_type"] = "continuous"
        model_info["outcome_model"] = "linear (Y ~ M + D + X)"
        model_info["mediator_model"] = "linear (M ~ D + X)"

    _result = CausalResult(
        method=(
            "Front-door adjustment (linear two-stage)"
            if continuous_d
            else "Front-door adjustment"
        ),
        estimand="dE[Y|do(D)]/dD" if continuous_d else "ATE",
        estimate=float(point),
        se=se,
        pvalue=pvalue,
        ci=ci,
        alpha=alpha,
        n_obs=n,
        model_info=model_info,
        _citation_key="front_door",
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.front_door",
            params={
                "y": y,
                "treat": treat,
                "mediator": mediator,
                "covariates": list(covariates) if covariates else None,
                "mediator_type": mediator_type,
                "integrate_by": integrate_by,
                "n_boot": n_boot,
                "n_mc": n_mc,
                "alpha": alpha,
                "seed": seed,
                "outcome_model": outcome_model,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result


def _linear_two_stage(
    Y: np.ndarray, D: np.ndarray, M: np.ndarray, X: Optional[np.ndarray]
) -> float:
    """Front door with linear models: (slope of M on D) x (slope of Y on M | D).

    With ``E[M | d, x] = a + b d + c'x`` and ``E[Y | d', m, x] = e + t m +
    g d' + h'x`` the front-door formula gives ``E[Y | do(d)]`` linear in
    ``d`` with slope ``b t`` (the ``g d'`` term is averaged over ``P(d')``
    and does not move with ``d``). DoWhy's
    ``frontdoor.two_stage_regression``.
    """
    exog = D.reshape(-1, 1) if X is None else np.column_stack([D, X])
    if not _mediator_varies(M, exog):
        raise IdentificationFailure(
            "front_door: the mediator is an exact linear function of the "
            "treatment (and covariates), so its coefficient in the outcome "
            "regression is not identified.",
            recovery_hint="The front-door formula needs variation in the "
            "mediator that the treatment does not determine.",
        )
    beta_m, _, _ = _ols_fit(M, exog)
    beta_y, _, _ = _ols_fit(Y, np.column_stack([M, exog]))
    return float(beta_m[1] * beta_y[1])


def _ols_fit(
    y: np.ndarray,
    X: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Minimal OLS with intercept; returns (beta, residuals)."""
    design = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ beta
    return beta, resid, design


def _mediator_varies(M: np.ndarray, X: Optional[np.ndarray]) -> bool:
    """Whether M has variation left once an intercept and X are partialled out."""
    design = (
        np.ones((len(M), 1)) if X is None else np.column_stack([np.ones(len(M)), X])
    )
    coef, *_ = np.linalg.lstsq(design, M, rcond=None)
    resid = M - design @ coef
    scale = max(float(np.max(np.abs(M))), 1.0) if len(M) else 1.0
    return bool(len(M) > 0 and float(np.max(np.abs(resid))) > 1e-9 * scale)


def _ols_predict(beta: np.ndarray, X: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones(X.shape[0]), X])
    return np.asarray(design @ beta, dtype=float)


def _logit_fit(y: np.ndarray, X: np.ndarray) -> Any:
    """Logistic regression — falls back to empirical mean on singular design.

    Thin wrapper over the shared ``core._glm_fit.safe_logit_fit`` primitive
    (kept as a module-level name so it stays mockable in tests).
    """
    from ..core._glm_fit import safe_logit_fit

    return safe_logit_fit(y, X)


def _treatment_logit_fit(d: np.ndarray, X: np.ndarray) -> Any:
    """Logit of the treatment on the covariates, for P(D=1 | X)."""
    from ..core._glm_fit import safe_logit_fit

    return safe_logit_fit(d, X)


def _logit_predict(fit: Any, X: np.ndarray, fallback: float) -> np.ndarray:
    from ..core._glm_fit import safe_logit_predict

    return np.asarray(safe_logit_predict(fit, X, fallback), dtype=float)


def _front_door_ate(
    Y: np.ndarray,
    D: np.ndarray,
    M: np.ndarray,
    X: Optional[np.ndarray],
    mediator_type: str,
    n_mc: int,
    rng: np.random.Generator,
    integrate_by: str = "marginal",
    outcome_model: str = "by_arm",
) -> Tuple[float, int, int]:
    """
    Compute front-door ATE on a single (bootstrap or original) sample.

    Returns the ATE, the number of mediator logits that fell back to the
    marginal P(M=1), and whether the treatment logit fell back to P(D=1).
    """
    n = len(Y)

    # P(D=d' | X): the inner sum over d' of the front-door formula weights
    # E[Y | D=d', M=m, X] by the treatment probability given the covariates
    # (the conditional front door). The marginal P(D=d') is right only when
    # X does not predict D; with covariates that do, it gave 0.78 for an
    # ATE of 1.13 (tests/test_inference_estimators_scan_oct2026.py).
    # Without covariates it is the marginal share, as before.
    p_d1: Any = float(np.mean(D))
    n_ps_fallback = 0
    if X is not None:
        fit_d = _treatment_logit_fit(D, X)
        n_ps_fallback = int(fit_d is None)
        p_d1 = _logit_predict(fit_d, X, float(p_d1))
    p_d0 = 1.0 - p_d1

    # Build feature matrices for outcome and mediator regressions.
    feat_ym: np.ndarray
    if X is None:
        feat_ym = M.reshape(-1, 1)  # outcome regression features: M
    else:
        feat_ym = np.column_stack([M, X])  # outcome regression: M, X

    # Outcome model: Y ~ M (+ X) separately for D=0 and D=1, so we can
    # evaluate E[Y|D=d', M=m, X] at each (d', m, x).
    mask1 = D == 1
    mask0 = D == 0
    if mask1.sum() < 2 or mask0.sum() < 2:
        raise RuntimeError("Insufficient support on D=0 or D=1 for outcome regression.")

    if outcome_model == "additive":
        # Pooled Y ~ D + M (+ X): one mediator slope for both arms.
        if not _mediator_varies(M, np.column_stack([D] if X is None else [D, X])):
            raise IdentificationFailure(
                "front_door: the mediator is an exact linear function of the "
                "treatment (and covariates), so its coefficient in the outcome "
                "regression is not identified.",
                recovery_hint=(
                    "The front-door formula needs variation in the mediator "
                    "that the treatment does not determine; with none, the "
                    "data cannot separate the mediator's effect from the "
                    "treatment's."
                ),
                diagnostics={"outcome_model": outcome_model},
            )
        beta_pool, _, _ = _ols_fit(Y, np.column_stack([D, feat_ym]))
        beta_y0 = np.concatenate([[beta_pool[0]], beta_pool[2:]])
        beta_y1 = np.concatenate([[beta_pool[0] + beta_pool[1]], beta_pool[2:]])
    else:
        # A regression of Y on M inside an arm where M does not vary has no
        # M coefficient. Least squares would return the minimum-norm
        # solution, which sets it to zero: E[Y | D=d, M=m] would be taken
        # not to depend on m in that arm, and the estimate would shrink by
        # that arm's share without a word.
        flat = [
            int(arm)
            for arm, mask in ((0, mask0), (1, mask1))
            if not _mediator_varies(M[mask], None if X is None else X[mask])
        ]
        if flat:
            raise IdentificationFailure(
                "front_door: the mediator does not vary among units with "
                f"treatment = {flat} (given the covariates), so "
                "E[Y | D, M] cannot be estimated there for the other "
                "mediator values. Positivity of M given D fails and the "
                "front-door formula is not identified without a functional "
                "form to extrapolate with.",
                recovery_hint=(
                    "outcome_model='additive' fits one pooled regression of "
                    "Y on D and M and extrapolates under no D-by-M "
                    "interaction (the linear two-stage front door). Report "
                    "it as resting on that assumption."
                ),
                diagnostics={"arms_without_mediator_variation": flat},
            )
        beta_y1, _, _ = _ols_fit(Y[mask1], feat_ym[mask1])
        beta_y0, _, _ = _ols_fit(Y[mask0], feat_ym[mask0])

    # Helper: E[Y | D=d', M=m_grid, X=x_row] for each obs
    def mu_dprime(
        d_prime_beta: np.ndarray,
        m_vec: np.ndarray,
        X_: Optional[np.ndarray],
    ) -> np.ndarray:
        feat: np.ndarray
        if X_ is None:
            feat = m_vec.reshape(-1, 1)
        else:
            feat = np.column_stack([m_vec, X_])
        return _ols_predict(d_prime_beta, feat)

    # ------------------------------------------------------------------
    # Mediator distribution P(M | D=d, X) — either Bernoulli (binary M)
    # or Gaussian (continuous M).
    # ------------------------------------------------------------------

    # Count mediator-model fallbacks (covariate-adjusted logit -> marginal
    # mean) so the caller can surface the silent degradation rather than
    # report a covariate-adjusted ATE that is actually unadjusted.
    n_logit_fallback = 0

    if mediator_type == "binary":
        # For each observation i, compute ATE contribution in closed form:
        #   ATE = E_x[ [P(M=1|D=1,x) - P(M=1|D=0,x)] * (μ(1) - μ(0)) ]
        # where μ(m) = p_d0 * E[Y|D=0,M=m,x] + p_d1 * E[Y|D=1,M=m,x].
        if X is None:
            # Pool probabilities
            p_m_given_d1 = float(np.mean(M[mask1]))
            p_m_given_d0 = float(np.mean(M[mask0]))
            p_m_d1 = np.full(n, p_m_given_d1)
            p_m_d0 = np.full(n, p_m_given_d0)
        else:
            fit1 = _logit_fit(M[mask1], X[mask1])
            fit0 = _logit_fit(M[mask0], X[mask0])
            # When a logit fit fails (singular/separated design,
            # non-convergence) _logit_predict substitutes the *unadjusted*
            # marginal P(M=1). That silently changes which estimator ran, so
            # track it instead of swallowing it.
            n_logit_fallback = int(fit1 is None) + int(fit0 is None)
            p_m_d1 = _logit_predict(fit1, X, float(np.mean(M[mask1])))
            p_m_d0 = _logit_predict(fit0, X, float(np.mean(M[mask0])))

        # μ(m=1) and μ(m=0) at each x
        one_vec = np.ones(n)
        zero_vec = np.zeros(n)
        mu_Y_given_d0_m1 = mu_dprime(beta_y0, one_vec, X)
        mu_Y_given_d1_m1 = mu_dprime(beta_y1, one_vec, X)
        mu_Y_given_d0_m0 = mu_dprime(beta_y0, zero_vec, X)
        mu_Y_given_d1_m0 = mu_dprime(beta_y1, zero_vec, X)

        mu_m1 = p_d0 * mu_Y_given_d0_m1 + p_d1 * mu_Y_given_d1_m1
        mu_m0 = p_d0 * mu_Y_given_d0_m0 + p_d1 * mu_Y_given_d1_m0

        ate = float(np.mean((p_m_d1 - p_m_d0) * (mu_m1 - mu_m0)))
        return ate, n_logit_fallback, n_ps_fallback

    # ------------------------------------------------------------------
    # Continuous mediator: Gaussian conditional model
    #     M | D=d, X ~ Normal(α_d + β_d' X, σ_d^2)
    # Monte Carlo integrate over M | D=d, X for each observation.
    # ------------------------------------------------------------------

    if X is None:
        feat_m = np.zeros((n, 0))
    else:
        feat_m = X

    beta_m1, resid_m1, _ = _ols_fit(M[mask1], feat_m[mask1])
    beta_m0, resid_m0, _ = _ols_fit(M[mask0], feat_m[mask0])

    # Gaussian sigmas
    sigma_m1 = float(np.std(resid_m1, ddof=max(1, feat_m.shape[1] + 1)))
    sigma_m0 = float(np.std(resid_m0, ddof=max(1, feat_m.shape[1] + 1)))
    sigma_m1 = max(sigma_m1, 1e-6)
    sigma_m0 = max(sigma_m0, 1e-6)

    # Means E[M|D=d, X] for every observation
    mean_m1 = _ols_predict(beta_m1, feat_m)
    mean_m0 = _ols_predict(beta_m0, feat_m)

    # Monte-Carlo integrate E[Y|do(D=d)] =
    # E_x E_{m|D=d,(·)} [Σ_{d'} P(d') E[Y|d',m,x]]
    # Two variants:
    #   'conditional'  — per-unit: m ~ N(μ_d(x_i), σ_d^2), X held at x_i.
    #                    Matches Fulcher et al. (2020) generalized front-door.
    #   'marginal'     — Pearl (1995) aggregate: for each MC draw, both X and
    #                    M are re-sampled from the population, so the outer
    #                    expectation integrates over baseline covariates via MC.
    if integrate_by == "conditional" or X is None:
        # Per-observation MC: m draw uses unit's own (μ_d, σ_d); X stays at x_i
        X_rep = None if X is None else np.repeat(X, n_mc, axis=0)
        mean_m1_rep = np.repeat(mean_m1, n_mc)
        mean_m0_rep = np.repeat(mean_m0, n_mc)
        eps = rng.standard_normal(n * n_mc)
        m_samples_d1 = mean_m1_rep + sigma_m1 * eps
        m_samples_d0 = mean_m0_rep + sigma_m0 * eps

        mu0_under_d1 = mu_dprime(beta_y0, m_samples_d1, X_rep)
        mu1_under_d1 = mu_dprime(beta_y1, m_samples_d1, X_rep)
        mu0_under_d0 = mu_dprime(beta_y0, m_samples_d0, X_rep)
        mu1_under_d0 = mu_dprime(beta_y1, m_samples_d0, X_rep)

        if X is None:
            q1: Any = p_d1
        else:
            q1 = np.repeat(p_d1, n_mc)
        q0 = 1.0 - q1
        inner_d1 = q0 * mu0_under_d1 + q1 * mu1_under_d1
        inner_d0 = q0 * mu0_under_d0 + q1 * mu1_under_d0

        inner_d1 = inner_d1.reshape(n, n_mc).mean(axis=1)
        inner_d0 = inner_d0.reshape(n, n_mc).mean(axis=1)
        return float(np.mean(inner_d1 - inner_d0)), n_logit_fallback, n_ps_fallback

    # 'marginal' — Pearl aggregate formulation. One global pool of
    # (x, m)-pairs drawn from the population-marginal distributions.
    sample_idx = rng.integers(0, n, size=n_mc)
    X_pool = X[sample_idx]
    mean_m1_pool = mean_m1[sample_idx]
    mean_m0_pool = mean_m0[sample_idx]
    eps = rng.standard_normal(n_mc)
    m_pool_d1 = mean_m1_pool + sigma_m1 * eps
    m_pool_d0 = mean_m0_pool + sigma_m0 * eps

    # E[Y | D=d', M=m, X=x] evaluated at each pooled (x, m)
    mu0_d1_pool = mu_dprime(beta_y0, m_pool_d1, X_pool)
    mu1_d1_pool = mu_dprime(beta_y1, m_pool_d1, X_pool)
    mu0_d0_pool = mu_dprime(beta_y0, m_pool_d0, X_pool)
    mu1_d0_pool = mu_dprime(beta_y1, m_pool_d0, X_pool)

    p1_pool = p_d1[sample_idx]
    p0_pool = 1.0 - p1_pool
    e_y_d1 = float(np.mean(p0_pool * mu0_d1_pool + p1_pool * mu1_d1_pool))
    e_y_d0 = float(np.mean(p0_pool * mu0_d0_pool + p1_pool * mu1_d0_pool))
    return e_y_d1 - e_y_d0, n_logit_fallback, n_ps_fallback


# Citation
CausalResult._CITATIONS["front_door"] = (
    "@article{pearl1995causal,\n"
    "  title={Causal Diagrams for Empirical Research},\n"
    "  author={Pearl, Judea},\n"
    "  journal={Biometrika},\n"
    "  volume={82},\n"
    "  number={4},\n"
    "  pages={669--688},\n"
    "  year={1995}\n"
    "}"
)
