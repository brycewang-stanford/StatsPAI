"""Bayesian marginal treatment effects (Heckman-Vytlacil).

The MTE is ``tau(u) = E[Y_1 - Y_0 | U_D = u]``, the effect on units at
the margin of treatment when the propensity is ``u``. Three
parameterisations are offered.

``'polynomial'`` (default) is local instrumental variables. Under the
Heckman-Vytlacil (2005) index model with additively separable
covariates, ``E[Y | P = p] = E[Y_0] + int_0^p tau(u) du``. With a
polynomial ``tau`` the right-hand side is linear in known functions of
``p``, and the model is that regression. It assumes neither normal errors
nor that the untreated outcome is unrelated to ``U_D``.

Before 1.39 this mode fitted ``Y = alpha + D * g(p)`` and called ``g`` a
"treatment-effect-at-propensity". That curve is the MTE only when the
untreated outcome does not depend on ``U_D``; with selection on levels it
is neither the MTE nor a LATE (in a normal design with a true MTE slope of
-0.8 it returned -0.14).

Model:

.. code-block:: text

    # Selection (first stage)
    # 'plugin' mode: logit MLE gives fixed p_i
    # 'joint'  mode: pi ~ Normal priors, D_i ~ Bernoulli(sigmoid(pi'W_i))

    # MTE structural equation:
    # 'polynomial' mode: tau(u) = b_0 + b_1 a(u) + ...,  a(u) = u or Phi^{-1}(u)
    #                    Y_i = alpha + beta_X' X_i
    #                          + sum_k b_k int_0^{p_i} a(u)^k du + eps_i
    # 'hv_latent'  mode: tau(u) = b_0 + b_1 u + ... (polynomial in latent U_D)
    #                    raw_U_i ~ Uniform(0, 1)
    #                    U_D_i = raw_U_i * p_i               if D_i = 1
    #                          = p_i + raw_U_i * (1 - p_i)   if D_i = 0
    #                    Y_i = alpha + beta_X' X_i + h(U_D_i)
    #                          + D_i * tau(U_D_i) + eps_i
    #                    (h: centred polynomial, E[Y_0 | U_D] - E[Y_0])

HV-augmentation factorisation (``hv_latent`` + ``joint``)
---------------------------------------------------------
This uses the *standard Form-2 data-augmentation factorisation*:

    p(Y, D, U_D | p, θ) = p(Y | U_D, D, θ) · p(U_D | D, p) · p(D | p)

    where p(U_D | D=1, p) = Uniform(0, p)
          p(U_D | D=0, p) = Uniform(p, 1)
          p(D=1 | p)       = p   (Bernoulli)

The truncated-uniform augmentation enforces the HV indicator
``D_i = 1{U_D_i < p_i}``, and the Bernoulli(D|p) term is the
correct marginal selection likelihood. BOTH are needed: dropping
the Bernoulli loses ~half the selection information and biases
``pi`` (empirically verified — `piZ` flipped sign in a counter-
factual test). Under this factorisation, marginalising out ``raw_U``
exactly recovers the standard HV likelihood
``p(Y, D | p, θ) = ∫ p(Y | U_D, D, θ) · p(U_D | D, p) dU_D · p(D|p)``
where the integral runs over ``[0, p]`` (if D=1) or ``[p, 1]``
(if D=0) against the truncated-uniform density.

**Memory note**: ``hv_latent`` registers a latent ``raw_U`` of
shape ``(n,)``, stored in the posterior as ``(chains, draws, n)``.
For large ``n`` this can exceed hundreds of megabytes; the function
emits a ``UserWarning`` when the product exceeds ~50M floats
(~400MB at f64).

References:
- Heckman, J. J., & Vytlacil, E. J. (2005). Structural equations,
  treatment effects, and econometric policy evaluation.
  *Econometrica*, 73(3), 669-738.
- Carneiro, Heckman & Vytlacil (2011). Estimating marginal returns
  to education. *AER*, 101(6), 2754-81.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple, Union, cast

import numpy as np
import pandas as pd
from scipy.special import expit

from .._aliases import accepts_aliases
from .._input_validation import check_columns
from ..exceptions import DataInsufficient
from ._base import (
    PROBIT_CLIP,
    BayesianMTEResult,
    _az_hdi_compat,
    _require_pymc,
    _sample_model,
    _validate_rope,
    _warn_convergence,
)


def _logit_propensity(
    Z: np.ndarray,
    X: Optional[np.ndarray],
    D: np.ndarray,
) -> np.ndarray:
    """Maximum-likelihood logit scores ``P(D=1 | Z, X)``, held inside
    ``[1e-4, 1 - 1e-4]`` so that the probit scale stays finite.

    The shared Newton fit of the matching module: no penalty, and the
    scores do not depend on the units of the regressors.
    """
    from ..matching._binary_fit import fit_binary_index

    W = Z.reshape(-1, 1) if Z.ndim == 1 else Z
    if X is not None:
        W = np.hstack([W, X])
    fit = fit_binary_index(W, D, "logit")
    ps = expit(fit["beta"][0] + W @ fit["beta"][1:])
    return cast(np.ndarray, np.clip(ps, 1e-4, 1 - 1e-4))


def _abscissa_moments(poly_u: int, selection: str) -> np.ndarray:
    """``int_0^1 a(u)^k du`` for ``k = 0..poly_u``: ``1 / (k + 1)``, or the
    moments of a standard normal (0 for odd, ``(k - 1)!!`` for even ``k``)
    on the probit scale."""
    if selection != "normal":
        return 1.0 / np.arange(1.0, poly_u + 2.0)
    return np.array(
        [
            0.0 if k % 2 else float(np.prod(np.arange(k - 1, 0, -2)))
            for k in range(poly_u + 1)
        ]
    )


def treated_untreated_functionals(
    p: np.ndarray, poly_u: int, selection: str = "uniform"
) -> Tuple[np.ndarray, np.ndarray]:
    """Weights of the MTE coefficients in the ATT and the ATU.

    The treated are the units with ``U_D < p``, so every unit contributes
    to the treated population in proportion to its propensity:

    * ``ATT = mean(int_0^{p_i} MTE(u) du) / mean(p_i)``
    * ``ATU = mean(int_{p_i}^1 MTE(u) du) / mean(1 - p_i)``

    as in :func:`statspai.mte`.
    """
    p = np.asarray(p, dtype=float)
    lower = integrated_mte_powers(p, poly_u, selection)
    full = _abscissa_moments(poly_u, selection)
    return (
        lower.mean(axis=0) / p.mean(),
        (full - lower).mean(axis=0) / (1.0 - p).mean(),
    )


def integrated_mte_powers(
    p: np.ndarray, poly_u: int, selection: str = "uniform"
) -> np.ndarray:
    """Regressors of the local IV form of a polynomial MTE.

    Column ``k`` is ``K_k(p) = int_0^p a(u)^k du`` with ``a(u) = u``
    (``selection='uniform'``) or ``a(u) = Phi^{-1}(u)``
    (``selection='normal'``), so that for ``MTE(u) = sum_k b_k a(u)^k``

        E[Y | P = p] = E[Y_0] + sum_k b_k K_k(p)

    (Heckman and Vytlacil 2005). On the probit scale
    ``K_k = int_{-inf}^{v} t^k phi(t) dt`` at ``v = Phi^{-1}(p)``:
    ``K_0 = p``, ``K_1 = -phi(v)``,
    ``K_k = -v^{k-1} phi(v) + (k - 1) K_{k-2}``.
    """
    p = np.asarray(p, dtype=float)
    if selection != "normal":
        return np.column_stack([p ** (k + 1) / (k + 1.0) for k in range(poly_u + 1)])
    from .._deferred import norm as _norm_dist

    p_c = np.clip(p, PROBIT_CLIP, 1 - PROBIT_CLIP)
    v = _norm_dist.ppf(p_c)
    phi = _norm_dist.pdf(v)
    cols = [p_c, -phi]
    for k in range(2, poly_u + 1):
        cols.append(-(v ** (k - 1)) * phi + (k - 1) * cols[k - 2])
    return np.column_stack(cols[: poly_u + 1])


@accepts_aliases(seed="random_state")
def bayes_mte(
    data: pd.DataFrame,
    y: str,
    treat: str,
    instrument: Union[str, Sequence[str]],
    covariates: Optional[List[str]] = None,
    *,
    first_stage: str = "plugin",
    mte_method: str = "polynomial",
    selection: str = "uniform",
    u_grid: Optional[np.ndarray] = None,
    poly_u: Optional[int] = None,
    prior_coef_sigma: float = 10.0,
    prior_mte_sigma: float = 5.0,
    prior_noise: float = 5.0,
    rope: Optional[Tuple[float, float]] = None,
    hdi_prob: float = 0.95,
    inference: str = "nuts",
    advi_iterations: int = 20000,
    draws: int = 2000,
    tune: int = 1000,
    chains: int = 4,
    target_accept: float = 0.9,
    random_state: int = 42,
    progressbar: bool = False,
) -> BayesianMTEResult:
    """Bayesian Marginal Treatment Effects.

    Parameters
    ----------
    data : pd.DataFrame
    y, treat, instrument : str
        Outcome, endogenous binary treatment, scalar instrument.
    covariates : list of str, optional
        Exogenous controls entering both stages.
    first_stage : {'plugin', 'joint'}, default ``'plugin'``
        Selection-equation strategy.

        - ``'plugin'`` : frequentist logit MLE on ``(Z, X) -> D``
          computed once; propensities, held inside ``[1e-4, 1 - 1e-4]``,
          enter the MTE polynomial as fixed constants. Fast and the
          v0.9.8 behaviour.
        - ``'joint'`` : first-stage logit coefficients live inside
          the PyMC graph with Normal priors and ``D ~ Bernoulli(p)``;
          the propensity ``p_i`` is a Deterministic and the MTE
          polynomial sees it directly, so first-stage uncertainty
          propagates into the MTE curve. 2-4× slower than plugin. With
          a strong instrument the two give nearly the same posterior
          (identical to two digits on 1,000 observations in a
          simulation).
    mte_method : {'polynomial', 'hv_latent', 'bivariate_normal'}, default
        ``'polynomial'``
        MTE parameterisation.

        - ``'polynomial'`` : local instrumental variables. With
          ``MTE(u) = sum_k b_k a(u)^k`` (``a(u) = u``, or
          ``Phi^{-1}(u)`` under ``selection='normal'``) the mean of the
          outcome given the propensity is
          ``E[Y | p] = alpha + sum_k b_k int_0^p a(u)^k du``
          (Heckman and Vytlacil 2005), and that is the regression
          fitted; ``alpha`` is ``E[Y_0]``. It needs additive
          separability of the covariates and a polynomial MTE, not
          normal errors, and it allows selection on the untreated
          outcome. Before 1.39 this mode fitted
          ``Y = alpha + D * g(p)``, whose ``g`` is the MTE only when
          the untreated outcome does not depend on ``U_D``; see
          ``MIGRATION.md``.
        - ``'hv_latent'`` : sample a latent ``U_D_i`` per unit from
          the HV-correct truncated uniform (via ``raw_U_i ~ U(0,1)``
          and a deterministic reparameterisation), then evaluate
          the polynomial at ``U_D_i``. The untreated outcome has its
          own polynomial in ``U_D_i`` (``b_sel``, added in 1.39), so
          selection on levels is not read as a treatment effect. Slower
          (adds shape-n latent; ``O(n·draws·chains)`` memory) but
          mathematically faithful. A UserWarning is emitted if the
          expected latent storage exceeds ~50M floats.
        - ``'bivariate_normal'`` : full textbook Heckman-Vytlacil
          trivariate-normal model ``(U_0, U_1, V) ~ N(0, Σ)`` with
          ``D = 1{Z'π > V}``. Identifies the structural intercept
          ``β_D = μ_1 - μ_0`` and the two error covariances
          ``σ_0V, σ_1V``, so ``MTE(v) = β_D + (σ_1V - σ_0V)·v`` is
          closed-form linear (no user polynomial choice). Requires
          ``selection='normal'`` (V-scale is the natural fit scale)
          and ``first_stage='joint'`` (to identify V). The structural
          equation gets inverse-Mills-ratio correction terms
          ``-D·σ_1V·λ_1(p) + (1-D)·σ_0V·λ_0(p)`` with
          ``λ_1(p) = φ(Φ^{-1}(p))/p`` and
          ``λ_0(p) = φ(Φ^{-1}(p))/(1-p)``.
          ``poly_u`` is ignored (the model is inherently linear in V).
          Exposes ``b_mte`` as a 2-vector Deterministic
          ``[β_D, σ_1V - σ_0V]`` so downstream ``mte_curve``,
          ``ATT/ATU`` and ``policy_effect`` code paths work without
          change.
    u_grid : np.ndarray, optional
        Grid of propensity-to-be-treated values on which to evaluate
        the MTE posterior. Default: ``np.linspace(0.05, 0.95, 19)``.
        The reported ATE is the average of the MTE over the range of
        this grid; the ATT and the ATU do not depend on it.
    poly_u : int, optional
        Polynomial order of the MTE in ``U_D``. ``poly_u=0`` reduces
        to a constant treatment effect; ``poly_u=2`` captures
        U-shaped or inverted-U selection on gains. Default resolves
        per ``mte_method``: 2 for ``'polynomial'`` / ``'hv_latent'``,
        and 1 for ``'bivariate_normal'`` (the model is inherently
        linear in ``V`` there and ignores any other value). Passing
        an explicit non-1 value with ``mte_method='bivariate_normal'``
        emits a UserWarning before the override.
    prior_mte_sigma : float, default 5.0
        SD on each MTE polynomial coefficient (Normal prior).
    prior_coef_sigma, prior_noise : float
        Priors on structural intercept + covariate slopes + residual SD.
    rope, hdi_prob, inference, advi_iterations, draws, tune, chains,
    target_accept, random_state, progressbar :
        See :func:`bayes_did`.

    Returns
    -------
    BayesianMTEResult
        With `.mte_curve` (DataFrame on ``u_grid``), `.ate`, `.att`,
        `.atu`, and `.plot_mte()`. The inherited
        :class:`BayesianCausalResult` summary fields carry the
        average of the MTE over the range of ``u_grid`` (ATE).

    Notes
    -----
    The treated are the units with ``U_D < p``. Therefore
    ``ATT = mean(int_0^{p_i} MTE(u) du) / mean(p_i)`` and
    ``ATU = mean(int_{p_i}^1 MTE(u) du) / mean(1 - p_i)``, over the whole
    sample, as in :func:`statspai.mte`. With ``first_stage='joint'`` the
    ``p_i`` are evaluated at the posterior mean of the first-stage
    coefficients.

    .. versionchanged:: 1.61.0
        ``att`` and ``atu`` averaged ``MTE(p_i)``, the effect at the margin
        of treatment, over the treated and the untreated. With selection on
        gains that puts them on the wrong side of the ATE. The plug-in
        propensity came from a ridge-penalised logit (scikit-learn,
        ``C = 1``) and is now the maximum-likelihood fit it was said to be.

    Examples
    --------
    >>> import statspai as sp
    >>> import pandas as pd
    >>> # Bayesian MTE curve over a propensity grid via NUTS
    >>> # (requires the `bayes` extra: pip install 'statspai[bayes]').
    >>> res = sp.bayes_mte(df, y='y', treat='d', instrument='z',
    ...                    poly_u=2,
    ...                    draws=500, tune=500, chains=2)  # doctest: +SKIP
    >>> res.ate, res.att, res.atu      # integrated summaries  # doctest: +SKIP
    >>> res.mte_curve  # doctest: +SKIP
    >>> # Policy-relevant effect with a ready-made weight builder:
    >>> res.policy_effect(sp.policy_weight_subsidy(0.3, 0.7))  # doctest: +SKIP
    """
    check_columns(
        data,
        {
            "y": y,
            "treat": treat,
            "instrument": instrument,
            "covariates": list(covariates) if covariates else None,
        },
        function="sp.bayes_mte",
    )
    pm, _ = _require_pymc()

    # Normalise instrument to a list so scalar and list-of-instruments
    # paths share the same downstream code. Back-compat: passing a
    # single string still works and returns the same posterior.
    if isinstance(instrument, str):
        iv_cols: List[str] = [instrument]
    else:
        iv_cols = list(instrument)
    if len(iv_cols) == 0:
        raise ValueError("instrument must name at least one column.")

    cov_cols = list(covariates) if covariates else []
    clean = data[[y, treat] + iv_cols + cov_cols].dropna().reset_index(drop=True)
    n = len(clean)
    if n < 50:
        raise ValueError(f"bayes_mte needs at least 50 observations; got {n}.")

    Y = clean[y].to_numpy(dtype=float)
    D = clean[treat].to_numpy(dtype=float)
    # 2-D Z of shape (n, k_iv). k_iv=1 recovers the scalar case.
    Z = clean[iv_cols].to_numpy(dtype=float)
    X = clean[cov_cols].to_numpy(dtype=float) if cov_cols else None
    uniq_D = np.unique(D)
    if not set(uniq_D).issubset({0.0, 1.0}):
        raise ValueError(
            f"Treatment '{treat}' must be binary 0/1; got unique values " f"{uniq_D}."
        )
    if uniq_D.size < 2:
        raise DataInsufficient(
            f"sp.bayes_mte: every observation has {treat!r} = {uniq_D[0]:g}; "
            "the marginal treatment effect needs treated and untreated units.",
            recovery_hint="Check the treatment column and the sample filters.",
        )

    if first_stage not in ("plugin", "joint"):
        raise ValueError(
            f"first_stage must be 'plugin' or 'joint'; got {first_stage!r}"
        )
    if mte_method not in ("polynomial", "hv_latent", "bivariate_normal"):
        raise ValueError(
            f"mte_method must be 'polynomial', 'hv_latent' or "
            f"'bivariate_normal'; got {mte_method!r}"
        )
    if selection not in ("uniform", "normal"):
        raise ValueError(
            f"selection must be 'uniform' or 'normal'; " f"got {selection!r}"
        )

    # Resolve `poly_u=None` to the method-appropriate default so that
    # the signature default no longer requires a fixed integer and
    # 'bivariate_normal' stops emitting a spurious "poly_u=2 -> 1"
    # warning on every default-arg call.
    if poly_u is None:
        poly_u = 1 if mte_method == "bivariate_normal" else 2

    # Bivariate-normal HV is inherently a V-scale joint-first-stage
    # model; raise loudly instead of silently mis-specifying. The
    # model also fixes poly_u=1 because MTE(v) is closed-form linear
    # in v under the trivariate-normal assumption; we accept any
    # user-supplied poly_u but override it so `b_mte` stays shape (2,).
    if mte_method == "bivariate_normal":
        if selection != "normal":
            raise ValueError(
                "mte_method='bivariate_normal' requires selection='normal' "
                "(the HV trivariate-normal model is on the probit V scale)."
            )
        if first_stage != "joint":
            raise ValueError(
                "mte_method='bivariate_normal' requires first_stage='joint' "
                "so the selection latent V is identified."
            )
        if poly_u != 1:
            import warnings

            warnings.warn(
                f"mte_method='bivariate_normal' is inherently linear in V; "
                f"overriding poly_u={poly_u} -> poly_u=1.",
                UserWarning,
                stacklevel=2,
            )
            poly_u = 1

    # hv_latent adds a shape-(n,) latent ``raw_U`` whose posterior
    # is stored as (chains, draws, n). Warn the user before they
    # wait 20 minutes to discover it ate 2GB of RAM.
    if mte_method == "hv_latent":
        expected_latent_floats = n * draws * chains
        if expected_latent_floats > 50_000_000:
            import warnings

            approx_gb = expected_latent_floats * 8 / (1024**3)
            warnings.warn(
                f"bayes_mte(mte_method='hv_latent') will register a "
                f"latent of shape (n={n},) whose posterior storage is "
                f"~{expected_latent_floats:,} floats "
                f"(~{approx_gb:.1f} GB at f64). Consider reducing "
                f"draws/chains or switching to mte_method='polynomial' "
                f"for larger data.",
                UserWarning,
                stacklevel=2,
            )

    # Set up grid and grid-powers up-front (used for MTE curve regardless
    # of which first-stage we choose).
    if u_grid is None:
        u_grid = np.linspace(0.05, 0.95, 19)
    else:
        u_grid = np.asarray(u_grid, dtype=float)

    # Under `selection='normal'`, the MTE polynomial is parameterised
    # on the probit-scale V = Φ^{-1}(U_D), not on U_D itself. The
    # posterior coefficients `b_mte` describe MTE(v) = Σ_k b_k · v^k
    # where v ∈ ℝ. We still report the curve indexed by `u` for user
    # convenience (propensity is the natural scale) but the underlying
    # powers sent to PyMC are built on v-space.
    if selection == "normal":
        from .._deferred import norm as _norm_dist

        v_grid = _norm_dist.ppf(u_grid)  # shape (n_grid,)
        u_grid_powers = np.column_stack([v_grid**k for k in range(poly_u + 1)])
    else:
        u_grid_powers = np.column_stack([u_grid**k for k in range(poly_u + 1)])

    # plugin mode only: in joint mode the propensity is part of the model
    propensity_mle = (
        _logit_propensity(Z, X, D) if first_stage == "plugin" else np.empty(0)
    )

    with pm.Model() as model:
        alpha = pm.Normal("alpha", mu=0.0, sigma=prior_coef_sigma)
        # For 'polynomial' and 'hv_latent' modes `b_mte` is the direct
        # polynomial-coefficient latent. For 'bivariate_normal' mode we
        # parameterise with (β_D, σ_0V, σ_1V) and expose `b_mte` as a
        # Deterministic of shape (2,) below so all downstream
        # posterior-summary code paths are untouched.
        if mte_method != "bivariate_normal":
            b_mte = pm.Normal(
                "b_mte",
                mu=0.0,
                sigma=prior_mte_sigma,
                shape=poly_u + 1,
            )

        # ------------------------------------------------------------------
        # First stage: produce a propensity expression ``p_expr`` that
        # is either a plain numpy array (plugin) or a PyMC tensor
        # (joint). In the joint path we also register the Bernoulli
        # likelihood on observed D.
        # ------------------------------------------------------------------
        if first_stage == "plugin":
            p_expr = propensity_mle  # fixed numpy array
        else:
            pi_intercept = pm.Normal(
                "pi_intercept",
                mu=0.0,
                sigma=prior_coef_sigma,
            )
            # pi_Z is a vector of length k_iv. For back-compat with
            # the scalar case, shape=(1,) broadcasts against a (n, 1)
            # Z matrix via pm.math.dot.
            k_iv = Z.shape[1]
            pi_Z = pm.Normal(
                "pi_Z",
                mu=0.0,
                sigma=prior_coef_sigma,
                shape=k_iv,
            )
            logit = pi_intercept + pm.math.dot(Z, pi_Z)
            if X is not None:
                pi_X = pm.Normal(
                    "pi_X",
                    mu=0.0,
                    sigma=prior_coef_sigma,
                    shape=X.shape[1],
                )
                logit = logit + pm.math.dot(X, pi_X)
            # Deliberately NOT a Deterministic — would add per-unit
            # per-draw memory blow-up. Propensity is recomputed
            # post-hoc from the coefficient posterior when needed for
            # ATT/ATU summaries.
            p_expr = pm.math.sigmoid(logit)
            pm.Bernoulli("d_obs", p=p_expr, observed=D.astype(int))

        # ------------------------------------------------------------------
        # MTE contribution: evaluate the polynomial at either the
        # propensity (polynomial mode: g(p_i)) or a latent U_D_i per
        # unit (hv_latent mode: tau(U_D_i)).
        # ``selection='normal'`` reparameterises the abscissa from
        # ``a ∈ [0, 1]`` (uniform scale) to ``v = Φ^{-1}(a) ∈ ℝ``
        # (probit scale). Under the strict HV linear-separable +
        # bivariate-normal assumption this is the frame where MTE
        # is linear (``poly_u=1``), matching Heckman (1979) /
        # HV 2005 exactly.
        # ------------------------------------------------------------------
        def _abscissa(a_expr: Any, is_numpy: bool) -> Any:
            """Transform a in [0,1] to v = Φ^{-1}(a) on the probit
            scale when ``selection == 'normal'``; otherwise pass
            through unchanged. Works on numpy arrays and PyMC
            tensors via ``pt.erfinv``."""
            if selection != "normal":
                return a_expr
            if is_numpy:
                from .._deferred import norm as _norm_dist

                return _norm_dist.ppf(np.clip(a_expr, PROBIT_CLIP, 1 - PROBIT_CLIP))
            import pytensor.tensor as pt

            a_safe = pm.math.clip(a_expr, PROBIT_CLIP, 1 - PROBIT_CLIP)
            # Φ^{-1}(p) = √2 · erfinv(2p - 1)
            # (np.sqrt, not pt.sqrt: pytensor takes the root of the literal 2.0
            # in single precision)
            return np.sqrt(2.0) * pt.erfinv(2.0 * a_safe - 1.0)

        def _integrated_powers_tensor(p_any: Any) -> list:
            """:func:`integrated_mte_powers` on a PyMC tensor."""
            if selection != "normal":
                return [p_any ** (k + 1) / (k + 1.0) for k in range(poly_u + 1)]
            import pytensor.tensor as pt

            v = _abscissa(p_any, is_numpy=False)
            p_c = pm.math.clip(p_any, PROBIT_CLIP, 1 - PROBIT_CLIP)
            phi = pt.exp(-0.5 * v * v) / np.sqrt(2.0 * np.pi)
            out = [p_c, -phi]
            for k in range(2, poly_u + 1):
                out.append(-(v ** (k - 1)) * phi + (k - 1) * out[k - 2])
            return out[: poly_u + 1]

        if mte_method == "polynomial":
            # Local IV: the mean of Y given the propensity is the
            # untreated mean plus the MTE integrated up to p. D does not
            # enter: conditioning on D as well would need a model of how
            # the untreated outcome varies with U_D, which is what
            # 'hv_latent' and 'bivariate_normal' add.
            if first_stage == "plugin":
                K_mat = integrated_mte_powers(p_expr, poly_u, selection)
                mte_contribution = pm.math.dot(K_mat, b_mte)
            else:
                K = _integrated_powers_tensor(p_expr)
                mte_contribution = sum(b_mte[k] * K[k] for k in range(poly_u + 1))
        elif mte_method == "bivariate_normal":
            # Full trivariate-normal HV:
            #   Y_1 = μ_1 + U_1,  Y_0 = μ_0 + U_0,  D = 1{Z'π > V}
            #   (U_0, U_1, V) ~ N(0, Σ)
            # Under joint normality, conditional on D and p_i = Φ(Z'π):
            #   E[Y|D=1, p] = μ_1 - σ_1V · φ(Φ^{-1}(p))/p
            #              = μ_1 - σ_1V · λ_1(p)
            #   E[Y|D=0, p] = μ_0 + σ_0V · φ(Φ^{-1}(p))/(1-p)
            #              = μ_0 + σ_0V · λ_0(p)
            # so the structural equation gains inverse-Mills-ratio
            # correction terms. MTE on V scale is closed-form linear:
            #   MTE(v) = β_D + (σ_1V - σ_0V) · v   where β_D = μ_1 - μ_0
            import pytensor.tensor as pt

            beta_D = pm.Normal("beta_D", mu=0.0, sigma=prior_mte_sigma)
            sigma_0V = pm.Normal("sigma_0V", mu=0.0, sigma=prior_mte_sigma)
            sigma_1V = pm.Normal("sigma_1V", mu=0.0, sigma=prior_mte_sigma)

            # Expose b_mte as Deterministic for downstream (mte_curve,
            # ATT/ATU, policy_effect) — they only read b_mte from the
            # posterior and never care that it's derived rather than
            # sampled. Shape (2,) matches poly_u=1.
            b_mte = pm.Deterministic("b_mte", pt.stack([beta_D, sigma_1V - sigma_0V]))

            # Build IMRs from the joint-first-stage p_expr (PyMC tensor).
            p_safe = pm.math.clip(p_expr, PROBIT_CLIP, 1 - PROBIT_CLIP)
            v_i = np.sqrt(2.0) * pt.erfinv(2.0 * p_safe - 1.0)  # Φ^{-1}(p)
            phi_v = pt.exp(-0.5 * v_i * v_i) / np.sqrt(2.0 * np.pi)
            lam1 = phi_v / p_safe  # λ_1(p) = φ(v)/p
            lam0 = phi_v / (1.0 - p_safe)  # λ_0(p) = φ(v)/(1-p)

            D_float = D.astype(float)
            mte_contribution = (
                D_float * beta_D
                - D_float * sigma_1V * lam1
                + (1.0 - D_float) * sigma_0V * lam0
            )
        else:  # 'hv_latent' — sample U_D_i per unit from the truncated
            # uniform induced by D_i and the current p_i estimate.
            # Reparameterisation keeps NUTS applicable:
            #   raw_U_i ~ Uniform(0, 1)
            #   D_i = 1: U_D_i = raw_U_i * p_i      ∈ [0, p_i]
            #   D_i = 0: U_D_i = p_i + raw_U_i*(1-p_i) ∈ [p_i, 1]
            # This yields U_D_i | D_i distributed as the correct
            # truncated uniform under the HV-2005 identification.
            raw_U = pm.Uniform("raw_U", lower=0.0, upper=1.0, shape=n)
            # Convert observed D into a float array usable in the
            # element-wise expression below.
            D_float = D.astype(float)
            U_D_i = D_float * raw_U * p_expr + (1.0 - D_float) * (
                p_expr + raw_U * (1.0 - p_expr)
            )
            abscissa = _abscissa(U_D_i, is_numpy=False)
            u_powers = [abscissa**k for k in range(poly_u + 1)]
            tau_i = sum(b_mte[k] * u_powers[k] for k in range(poly_u + 1))
            mte_contribution = D_float * tau_i
            # The untreated outcome may depend on U_D too (selection on
            # levels, not only on gains): E[Y_0 | U_D] = alpha + h(U_D),
            # with h a polynomial of the same order centred so that
            # alpha stays E[Y_0]. Without h the treated-untreated
            # contrast at a given U_D is read as the MTE even when it is
            # partly selection.
            if poly_u >= 1:
                b_sel = pm.Normal("b_sel", mu=0.0, sigma=prior_mte_sigma, shape=poly_u)
                centre = _abscissa_moments(poly_u, selection)
                for k in range(1, poly_u + 1):
                    mte_contribution = mte_contribution + b_sel[k - 1] * (
                        u_powers[k] - centre[k]
                    )

        structural = alpha + mte_contribution
        if X is not None:
            beta_X = pm.Normal(
                "beta_X",
                mu=0.0,
                sigma=prior_coef_sigma,
                shape=X.shape[1],
            )
            structural = structural + pm.math.dot(X, beta_X)

        sigma_eps = pm.HalfNormal("sigma_eps", sigma=prior_noise)
        pm.Normal("y_obs", mu=structural, sigma=sigma_eps, observed=Y)

    trace = _sample_model(
        model,
        inference=inference,
        draws=draws,
        tune=tune,
        chains=chains,
        target_accept=target_accept,
        random_state=random_state,
        progressbar=progressbar,
        advi_iterations=advi_iterations,
    )

    # MTE posterior on the grid:
    # mte_samples[s, k] = sum_j b_mte[s, j] * u_grid[k]^j
    b_mte_post = trace.posterior["b_mte"].values.reshape(-1, poly_u + 1)
    mte_samples = b_mte_post @ u_grid_powers.T  # (S, n_grid)

    _, az = _require_pymc()
    curve_rows = []
    # Under `selection='normal'` we also expose the underlying
    # probit-scale abscissa ``v = Φ^{-1}(u)`` so users who fit in V
    # can plot their posterior on the scale it was fit on, without
    # having to recompute the transform themselves.
    if selection == "normal":
        from .._deferred import norm as _norm_dist

        v_grid_out = _norm_dist.ppf(np.clip(u_grid, PROBIT_CLIP, 1 - PROBIT_CLIP))
    else:
        v_grid_out = None
    for k, u in enumerate(u_grid):
        col = mte_samples[:, k]
        hdi = _az_hdi_compat(col, hdi_prob=hdi_prob)
        row = {
            "u": float(u),
            "posterior_mean": float(np.mean(col)),
            "posterior_sd": float(np.std(col, ddof=1)),
            "hdi_low": float(hdi[0]),
            "hdi_high": float(hdi[1]),
            "prob_positive": float(np.mean(col > 0)),
        }
        if v_grid_out is not None:
            row["v"] = float(v_grid_out[k])
        curve_rows.append(row)
    mte_curve = pd.DataFrame(curve_rows)

    # Integrated summaries (trapezoidal integration over u_grid)
    # the average of MTE(u) over the range of u_grid
    ate_samples = np.trapezoid(mte_samples, x=u_grid, axis=1) / (
        u_grid.max() - u_grid.min()
    )

    # ATT / ATU integrate the MTE over the values of U_D of the treated
    # (below the propensity) and of the untreated (above it).
    # - In 'plugin' mode these are the MLE propensities (fixed).
    # - In 'joint' mode we post-compute per-unit propensity from the
    #   first-stage coefficient posterior (rather than storing a
    #   per-unit Deterministic in the trace, which blows up memory
    #   at shape (chains, draws, n)). Using the posterior mean of
    #   the coefficients is a natural point summary.
    if first_stage == "joint":
        pi0_mean = float(trace.posterior["pi_intercept"].values.mean())
        # pi_Z is shape (k_iv,). Collapse (chains, draws, k_iv) to
        # posterior-mean vector of length k_iv.
        piZ_mean = trace.posterior["pi_Z"].values.reshape(-1, Z.shape[1]).mean(axis=0)
        lin = pi0_mean + Z @ piZ_mean
        if X is not None and "pi_X" in trace.posterior:
            piX_mean = (
                trace.posterior["pi_X"].values.reshape(-1, X.shape[1]).mean(axis=0)
            )
            lin = lin + X @ piX_mean
        U_pop = 1.0 / (1.0 + np.exp(-lin))
    else:
        U_pop = propensity_mle
    w_att, w_atu = treated_untreated_functionals(U_pop, poly_u, selection)

    def _integrated_effect(
        weights: np.ndarray,
    ) -> Tuple[float, float, float, float, float]:
        """Posterior ``(mean, sd, hdi_lower, hdi_high, prob_positive)`` of
        ``weights' b_mte``."""
        samples = b_mte_post @ weights
        hdi = _az_hdi_compat(samples, hdi_prob=hdi_prob)
        return (
            float(samples.mean()),
            float(samples.std(ddof=1)),
            float(hdi[0]),
            float(hdi[1]),
            float(np.mean(samples > 0)),
        )

    att_mean, att_sd, att_hdi_lo, att_hdi_hi, att_prob_pos = _integrated_effect(w_att)
    atu_mean, atu_sd, atu_hdi_lo, atu_hdi_hi, atu_prob_pos = _integrated_effect(w_atu)

    # Primary estimand: average MTE (ATE integral)
    ate_mean = float(ate_samples.mean())
    ate_median = float(np.median(ate_samples))
    ate_sd = float(ate_samples.std(ddof=1))
    ate_hdi = _az_hdi_compat(ate_samples, hdi_prob=hdi_prob)
    prob_pos_ate = float(np.mean(ate_samples > 0))
    rope = _validate_rope(rope)
    prob_rope = (
        None
        if rope is None
        else float(np.mean((ate_samples > rope[0]) & (ate_samples < rope[1])))
    )

    # R-hat / ESS on the average-MTE derived quantity — not perfect
    # but honest: we take the rhat/ess of the driving coefficients
    # (b_mte) and report the maximum/minimum across them.
    try:
        rhat_series = az.rhat(trace, var_names=["b_mte"])["b_mte"].values
        rhat = float(np.nanmax(rhat_series))
    except Exception as exc:
        from ..core._fallback import warn_fallback
        from ..exceptions import ConvergenceWarning

        warn_fallback(
            "R-hat computation",
            exc,
            "chain convergence could not be verified for this fit",
            category=ConvergenceWarning,
        )
        rhat = float("nan")
    try:
        ess_series = az.ess(trace, var_names=["b_mte"])["b_mte"].values
        ess = float(np.nanmin(ess_series))
    except Exception as exc:
        from ..core._fallback import warn_fallback
        from ..exceptions import ConvergenceWarning

        warn_fallback(
            "effective-sample-size computation",
            exc,
            "the effective sample size is unknown for this fit",
            category=ConvergenceWarning,
        )
        ess = float("nan")
    _warn_convergence(trace, rhat, ess)

    model_info = {
        "inference": inference,
        "first_stage": first_stage,
        "mte_method": mte_method,
        "selection": selection,
        "draws": draws,
        "tune": tune,
        "chains": chains,
        "target_accept": target_accept,
        "poly_u": poly_u,
        "u_grid": u_grid.tolist(),
        # `instruments` is always a list regardless of whether the
        # user passed a scalar or list to keep downstream code from
        # branching on type (cf. v0.9.11 round-B review).
        "instruments": iv_cols,
        "n_instruments": len(iv_cols),
        "covariates": cov_cols,
        "prior_mte_sigma": prior_mte_sigma,
        "prior_coef_sigma": prior_coef_sigma,
        "prior_noise": prior_noise,
        # one propensity score per unit (the MLE in plug-in mode, the
        # posterior-mean index in joint mode), for the policy weights:
        # sp.policy_weight_prte(shift, propensity=...) and friends
        "propensity": np.asarray(U_pop, dtype=float).tolist(),
    }

    # The method label names the parameterisation behind the curve.
    fs_label = "joint" if first_stage == "joint" else "plug-in"
    scale_label = "V scale (probit)" if selection == "normal" else "U_D scale (uniform)"
    if mte_method == "hv_latent":
        method_label = (
            f"Bayesian HV-latent MTE on {scale_label} "
            f"(poly_u={poly_u}, {fs_label} first stage)"
        )
    elif mte_method == "bivariate_normal":
        # Textbook Heckman-Vytlacil: full trivariate-normal structural
        # model with closed-form linear MTE on V scale. The method
        # label explicitly says "trivariate-normal" so users reading
        # tables know which structural assumption backs the posterior.
        method_label = (
            f"Bayesian HV trivariate-normal MTE on {scale_label} "
            f"(closed-form linear, {fs_label} first stage)"
        )
    else:
        method_label = (
            f"Bayesian local-IV MTE on {scale_label} "
            f"(poly_u={poly_u}, {fs_label} first stage)"
        )
    return BayesianMTEResult(
        method=method_label,
        estimand="ATE (integrated MTE)",
        posterior_mean=ate_mean,
        posterior_median=ate_median,
        posterior_sd=ate_sd,
        hdi_lower=float(ate_hdi[0]),
        hdi_upper=float(ate_hdi[1]),
        prob_positive=prob_pos_ate,
        prob_rope=prob_rope,
        rhat=rhat,
        ess=ess,
        n_obs=n,
        hdi_prob=hdi_prob,
        trace=trace,
        model_info=model_info,
        mte_curve=mte_curve,
        u_grid=u_grid,
        ate=ate_mean,
        att=att_mean,
        atu=atu_mean,
        selection=selection,
        att_sd=att_sd,
        att_hdi_lower=att_hdi_lo,
        att_hdi_upper=att_hdi_hi,
        att_prob_positive=att_prob_pos,
        atu_sd=atu_sd,
        atu_hdi_lower=atu_hdi_lo,
        atu_hdi_upper=atu_hdi_hi,
        atu_prob_positive=atu_prob_pos,
    )
