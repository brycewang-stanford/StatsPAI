"""
G-estimation for Dynamic Treatment Regimes.

Estimates the optimal treatment rule in a two-stage setting using
the structural nested mean model (SNMM):

    E[Y(a1, a2) - Y(0, a2) | H1] = psi1 * a1 * f1(H1)
    E[Y(a1, a2) - Y(a1, 0) | H2] = psi2 * a2 * f2(H2)

where H_t is the history up to stage t.

The algorithm works backwards from the last stage:
1. Stage 2: estimate psi2 by regressing Y - psi2*A2*f2(H2) on A2
   (find psi2 that makes residuals uncorrelated with A2 given H2).
2. Stage 1: using the "de-blipped" outcome Y_tilde = Y - psi2*A2*f2(H2),
   estimate psi1 similarly.

References
----------
Robins, J. M. (2004). "Optimal Structural Nested Models."
Murphy, S. A. (2003). "Optimal Dynamic Treatment Regimes." [@robins2004optimal]
"""

import warnings
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from .._aliases import accepts_aliases
from .._input_validation import weight_rule
from ..core.results import CausalResult
from ..exceptions import ColumnNotFound, MethodIncompatibility, NumericalInstability
from ._stacked import stacked_sandwich


@accepts_aliases(seed="random_state")
@weight_rule("g_estimation")
def g_estimation(
    data: pd.DataFrame,
    y: str,
    treatments: List[str],
    covariates_by_stage: List[List[str]],
    propensity_covariates: Optional[List[List[str]]] = None,
    alpha: float = 0.05,
    n_bootstrap: int = 500,
    random_state: int = 42,
    propensity_model: str = "logit",
    weights: Optional[str] = None,
    effect_modifiers: Optional[List[List[str]]] = None,
    se_method: str = "bootstrap",
) -> CausalResult:
    """
    G-estimation for a multi-stage dynamic treatment regime.

    Parameters
    ----------
    data : pd.DataFrame
        Input data.
    y : str
        Final outcome variable.
    treatments : list of str
        Treatment variables at each stage, in temporal order.
        E.g., ['A1', 'A2'] for a two-stage DTR.
    covariates_by_stage : list of list of str
        Covariates (tailoring variables) available at each stage.
        covariates_by_stage[k] are the variables available when
        deciding treatment k.
    propensity_covariates : list of list of str, optional
        Covariates for propensity model at each stage.
        If None, uses covariates_by_stage.
    alpha : float, default 0.05
    n_bootstrap : int, default 500
    random_state : int, default 42
    propensity_model : {'logit', 'linear'}, default 'logit'
        Model for ``E[A_k | propensity covariates]`` in the g-estimating
        equation ``sum (A_k - A_hat_k) (Y~ - X_k beta - psi_k A_k) = 0``
        (solved jointly with ``sum X_k (Y~ - X_k beta - psi_k A_k) = 0``,
        ``X_k`` = ``[1, covariates_by_stage[k]]``). ``'logit'`` is the
        logistic MLE that R ``DTRreg(method = "gest")`` fits for a binary
        treatment. ``'linear'`` is a linear-probability OLS fit; with
        propensity covariates equal to the stage covariates it reduces
        ``psi_k`` to the OLS coefficient on ``A_k`` in ``Y~ ~ X_k + A_k``.
    weights : str, optional
        Column of non-negative weights, such as inverse-probability-of-
        censoring weights when the outcome is missing for some units
        (Hernan and Robins, *What If*, Program 14.2). Both the propensity
        model and the g-estimating equation are weighted. Rows with a zero
        weight leave the sample. The bootstrap resamples rows with their
        weights; it treats the weights as known, so when they were
        estimated, resample the whole procedure instead.
    effect_modifiers : list of list of str, optional
        Per stage, numeric columns ``V`` the treatment effect varies with:
        the stage's blip is ``(psi_0 + psi_1' V) a`` instead of the
        constant ``psi a`` (*What If*, Program 14.3, two-parameter model).
        The coefficients and their bootstrap standard errors are in
        ``model_info['blip_coefficients']`` / ``['blip_se']``; the stage's
        ``blip_estimate`` is then the blip averaged over the sample, and
        its rule reads "Treat if blip > 0".
    se_method : {'bootstrap', 'sandwich'}, default 'bootstrap'
        ``'sandwich'`` gives closed-form standard errors from the stacked
        estimating equations of every stage: the treatment model, the
        treatment-free model and the blip, with the later stages' blips
        entering the earlier stages' outcomes. ``n_bootstrap`` is then not
        used. For one stage this is the robust error of R ``drgee``
        without its factor ``sqrt(n / (n - 1))``. ``DTRreg(var.estim =
        "sandwich")`` takes the treatment model as known, so its errors
        differ a little (usually they are larger).

    Notes
    -----
    Before 1.29 ``propensity_covariates`` was accepted and silently
    ignored and the propensity was always the linear-probability fit on
    ``covariates_by_stage``; ``propensity_model='linear'`` without
    ``propensity_covariates`` reproduces those numbers. The blip at every
    stage is the constant ``psi_k * a_k``, so ``estimand`` is the sum of
    the stage blips (the effect of always- versus never-treating), which
    is also the optimal regime's value gain only when every ``psi_k > 0``.

    Returns
    -------
    CausalResult
        detail has stage-level blip function estimates.
        model_info contains optimal treatment rules.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> x1 = rng.normal(size=n)
    >>> x2 = rng.normal(size=n)
    >>> x3 = rng.normal(size=n)
    >>> a1 = rng.integers(0, 2, size=n)
    >>> a2 = rng.integers(0, 2, size=n)
    >>> y = 1.0 * a1 + 0.5 * a2 + x1 + 0.5 * x2 + rng.normal(size=n)
    >>> df = pd.DataFrame({
    ...     "outcome": y, "A1": a1, "A2": a2,
    ...     "x1": x1, "x2": x2, "x3": x3,
    ... })
    >>> result = sp.g_estimation(
    ...     df, y='outcome',
    ...     treatments=['A1', 'A2'],
    ...     covariates_by_stage=[['x1', 'x2'], ['x1', 'x2', 'x3']],
    ...     n_bootstrap=50, random_state=0,
    ... )
    >>> result.model_info['n_stages']
    2
    """
    # ``I(age**2)``, ``C(edu)`` and ``a:b`` entries, and text columns
    data, covariates_by_stage = _expand_stages(data, covariates_by_stage, treatments)
    if propensity_covariates is not None:
        data, propensity_covariates = _expand_stages(
            data, propensity_covariates, treatments
        )
    est = GEstimation(
        data=data,
        y=y,
        treatments=treatments,
        covariates_by_stage=covariates_by_stage,
        propensity_covariates=propensity_covariates,
        alpha=alpha,
        n_bootstrap=n_bootstrap,
        random_state=random_state,
        propensity_model=propensity_model,
        weights=weights,
        effect_modifiers=effect_modifiers,
        se_method=se_method,
    )
    return est.fit()


class GEstimation:
    """
    G-estimation for dynamic treatment regimes via SNMM.

    Parameters
    ----------
    data : pd.DataFrame
    y : str
    treatments : list of str
    covariates_by_stage : list of list of str
    propensity_covariates : list of list of str, optional
    alpha : float
    n_bootstrap : int
    random_state : int
    propensity_model : {'logit', 'linear'}
    weights : str, optional
    effect_modifiers : list of list of str, optional
    se_method : {'bootstrap', 'sandwich'}

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> x1 = rng.normal(size=n)
    >>> x2 = rng.normal(size=n)
    >>> x3 = rng.normal(size=n)
    >>> a1 = rng.integers(0, 2, size=n)
    >>> a2 = rng.integers(0, 2, size=n)
    >>> y = 1.0 * a1 + 0.5 * a2 + x1 + 0.5 * x2 + rng.normal(size=n)
    >>> df = pd.DataFrame({
    ...     "outcome": y, "A1": a1, "A2": a2,
    ...     "x1": x1, "x2": x2, "x3": x3,
    ... })
    >>> est = sp.GEstimation(
    ...     df, y="outcome",
    ...     treatments=["A1", "A2"],
    ...     covariates_by_stage=[["x1", "x2"], ["x1", "x2", "x3"]],
    ...     n_bootstrap=50, random_state=0,
    ... )
    >>> res = est.fit()
    >>> res.model_info["n_stages"]
    2
    """

    @weight_rule("g_estimation")
    def __init__(
        self,
        data: pd.DataFrame,
        y: str,
        treatments: List[str],
        covariates_by_stage: List[List[str]],
        propensity_covariates: Optional[List[List[str]]] = None,
        alpha: float = 0.05,
        n_bootstrap: int = 500,
        random_state: int = 42,
        propensity_model: str = "logit",
        weights: Optional[str] = None,
        effect_modifiers: Optional[List[List[str]]] = None,
        se_method: str = "bootstrap",
    ) -> None:
        if se_method not in ("bootstrap", "sandwich"):
            raise MethodIncompatibility(
                "g_estimation: se_method must be 'bootstrap' or 'sandwich'; got "
                f"{se_method!r}.",
                recovery_hint="Use se_method='sandwich' for closed-form errors.",
            )
        self.se_method = se_method
        if propensity_model not in ("logit", "linear"):
            raise MethodIncompatibility(
                "propensity_model must be 'logit' or 'linear', got "
                f"{propensity_model!r}"
            )
        self.propensity_model = propensity_model
        self.weights = weights
        if effect_modifiers is not None and len(effect_modifiers) != len(treatments):
            raise MethodIncompatibility(
                f"effect_modifiers has {len(effect_modifiers)} entries but "
                f"{len(treatments)} treatments were specified",
                recovery_hint="Pass one list per treatment ([] for a stage "
                "with a constant effect).",
            )
        self.effect_modifiers = [list(m) for m in (effect_modifiers or [])] or [
            [] for _ in treatments
        ]
        if propensity_covariates is not None and len(propensity_covariates) != len(
            treatments
        ):
            raise MethodIncompatibility(
                f"propensity_covariates has {len(propensity_covariates)} entries "
                f"but {len(treatments)} treatments were specified",
                recovery_hint="Pass one covariate list per treatment.",
            )
        self.data = data
        self.y = y
        self.treatments = treatments
        self.covariates_by_stage = covariates_by_stage
        self.propensity_covariates = propensity_covariates or covariates_by_stage
        self.alpha = alpha
        self.n_bootstrap = n_bootstrap
        self.random_state = random_state
        self.n_stages = len(treatments)

        if len(covariates_by_stage) != self.n_stages:
            raise ValueError(
                f"covariates_by_stage has {len(covariates_by_stage)} entries "
                f"but {self.n_stages} treatments were specified"
            )

    def fit(self) -> CausalResult:
        """Run G-estimation backward induction."""
        all_cols = [self.y] + self.treatments
        for stage_covs in self.covariates_by_stage:
            all_cols.extend(stage_covs)
        for stage_covs in self.propensity_covariates:
            all_cols.extend(stage_covs)
        for stage_mods in self.effect_modifiers:
            all_cols.extend(stage_mods)
        if self.weights is not None:
            all_cols.append(self.weights)
        all_cols = list(dict.fromkeys(all_cols))

        missing = [c for c in all_cols if c not in self.data.columns]
        if missing:
            avail = set(self.data.columns)
            named = {"y": self.y}
            if self.weights is not None:
                named["weights"] = self.weights
            named.update({f"treatments[{i}]": t for i, t in enumerate(self.treatments)})
            groups = [("covariates_by_stage", self.covariates_by_stage)]
            if self.propensity_covariates is not self.covariates_by_stage:
                groups.append(("propensity_covariates", self.propensity_covariates))
            if any(self.effect_modifiers):
                groups.append(("effect_modifiers", self.effect_modifiers))
            for arg, stages in groups:
                for i, stage_covs in enumerate(stages):
                    for j, c in enumerate(stage_covs):
                        named[f"{arg}[{i}][{j}]"] = c
            raise ColumnNotFound.from_missing(
                {k: c for k, c in named.items() if c not in avail},
                self.data.columns,
                message=f"Columns not found in data: {missing}",
            )

        clean = self.data[all_cols].dropna()
        W: Optional[np.ndarray] = None
        if self.weights is not None:
            w_all = clean[self.weights].to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(w_all)) or np.any(w_all < 0):
                raise MethodIncompatibility(
                    f"g_estimation: weights column {self.weights!r} must be "
                    "finite and non-negative.",
                    diagnostics={"n_negative": int(np.sum(w_all < 0))},
                )
            clean = clean.loc[w_all > 0]
            W = clean[self.weights].to_numpy(dtype=np.float64)
        n = len(clean)

        Y = clean[self.y].values.astype(np.float64)
        A = [clean[t].values.astype(np.float64) for t in self.treatments]
        X_stages = [
            clean[covs].values.astype(np.float64) for covs in self.covariates_by_stage
        ]
        P_stages = [
            clean[covs].values.astype(np.float64) for covs in self.propensity_covariates
        ]

        M_stages = [
            clean[mods].values.astype(np.float64) for mods in self.effect_modifiers
        ]

        # Backward induction
        psi_estimates, optimal_rules = self._backward_induction(
            Y, A, X_stages, n, P_stages, W, M_stages
        )
        blip_coefs = [c.copy() for c in self._last_coefs]
        total_value = float(sum(psi_estimates))  # sum of the stage effects
        if self.se_method == "sandwich":
            se_psis, se_total, se_coefs = stacked_sandwich(
                Y,
                A,
                X_stages,
                P_stages,
                M_stages,
                blip_coefs,
                weights=W,
                propensity_model=self.propensity_model,
            )
            n_failed = 0
        else:
            se_psis, se_total, se_coefs, n_failed = self._bootstrap(
                Y, A, X_stages, P_stages, W, M_stages
            )

        z_crit = sp_stats.norm.ppf(1 - self.alpha / 2)

        if se_total > 0:
            pvalue = float(2 * sp_stats.norm.sf(abs(total_value / se_total)))
        else:
            pvalue = 0.0

        ci = (total_value - z_crit * se_total, total_value + z_crit * se_total)

        detail_rows = []
        for k in range(self.n_stages):
            detail_rows.append(
                {
                    "stage": k + 1,
                    "treatment": self.treatments[k],
                    "blip_estimate": psi_estimates[k],
                    "se": se_psis[k],
                    "optimal_rule": optimal_rules[k],
                }
            )
        detail = pd.DataFrame(detail_rows)

        model_info = {
            "n_stages": self.n_stages,
            "psi_estimates": list(psi_estimates),
            "optimal_rules": optimal_rules,
            "total_value_optimal": float(total_value),
            "propensity_model": self.propensity_model,
            "propensity_covariates": [list(c) for c in self.propensity_covariates],
            "weights": self.weights,
            "se_method": self.se_method,
            "n_bootstrap_failed": n_failed,
        }
        if any(self.effect_modifiers):
            names = [
                [t] + [f"{t}:{m_}" for m_ in mods]
                for t, mods in zip(self.treatments, self.effect_modifiers)
            ]
            model_info["effect_modifiers"] = [list(m_) for m_ in self.effect_modifiers]
            model_info["blip_coefficients"] = [
                dict(zip(nm, map(float, c))) for nm, c in zip(names, blip_coefs)
            ]
            model_info["blip_se"] = [
                dict(zip(nm, map(float, sc))) for nm, sc in zip(names, se_coefs)
            ]

        return CausalResult(
            method="G-Estimation (Robins 2004)",
            estimand="Optimal DTR Value",
            estimate=float(total_value),
            se=se_total,
            pvalue=pvalue,
            ci=ci,
            alpha=self.alpha,
            n_obs=n,
            detail=detail,
            model_info=model_info,
            _citation_key="g_estimation",
        )

    def _bootstrap(
        self,
        Y: np.ndarray,
        A: List[np.ndarray],
        X_stages: List[np.ndarray],
        P_stages: List[np.ndarray],
        W: Optional[np.ndarray],
        M_stages: List[np.ndarray],
    ) -> Tuple[np.ndarray, float, List[np.ndarray], int]:
        """Standard errors of the stage effects, their sum and the blip
        coefficients from resampled rows, and the number of samples lost."""
        n = len(Y)
        boot_coefs: List[List[np.ndarray]] = [[] for _ in range(self.n_stages)]

        rng = np.random.RandomState(self.random_state)
        boot_psis = np.zeros((self.n_bootstrap, self.n_stages))

        for b in range(self.n_bootstrap):
            idx = rng.choice(n, size=n, replace=True)
            Y_b = Y[idx]
            A_b = [a[idx] for a in A]
            X_b = [x[idx] for x in X_stages]
            P_b = [x[idx] for x in P_stages]
            W_b = None if W is None else W[idx]
            M_b = [m_[idx] for m_ in M_stages]
            psis_b, _ = self._backward_induction(Y_b, A_b, X_b, n, P_b, W_b, M_b)
            boot_psis[b] = psis_b
            for k in range(self.n_stages):
                boot_coefs[k].append(self._last_coefs[k])

        # a resample in which the blip is not identified (no overlap left in
        # the treatment model) has no estimate: it is left out, and counted
        usable = np.isfinite(boot_psis).all(axis=1)
        n_failed = int((~usable).sum())
        if usable.sum() < max(2, self.n_bootstrap // 2) and self.n_bootstrap > 1:
            raise NumericalInstability(
                f"g_estimation: the effect is not identified in {n_failed} of "
                f"{self.n_bootstrap} bootstrap samples.",
                recovery_hint="Use fewer propensity covariates, or check "
                "overlap in the treatment model.",
                diagnostics={"n_failed": n_failed, "n_bootstrap": self.n_bootstrap},
            )
        if n_failed:
            warnings.warn(
                f"g_estimation: {n_failed} of {self.n_bootstrap} bootstrap "
                "samples do not identify the effect and are left out of the "
                "standard errors.",
                UserWarning,
                stacklevel=3,
            )
            boot_psis = boot_psis[usable]
            boot_coefs = [
                [c for c, ok in zip(stage, usable) if ok] for stage in boot_coefs
            ]

        se_psis = np.std(boot_psis, axis=0, ddof=1)

        se_total = float(np.std(np.sum(boot_psis, axis=1), ddof=1))
        se_coefs = [np.std(np.vstack(bc), axis=0, ddof=1) for bc in boot_coefs]
        return se_psis, se_total, se_coefs, n_failed

    def _backward_induction(
        self,
        Y: np.ndarray,
        A: List[np.ndarray],
        X_stages: List[np.ndarray],
        n: int,
        P_stages: Optional[List[np.ndarray]] = None,
        W: Optional[np.ndarray] = None,
        M_stages: Optional[List[np.ndarray]] = None,
    ) -> Tuple[np.ndarray, List[str]]:
        """Backward induction for G-estimation."""
        if P_stages is None:
            P_stages = X_stages
        coefs: List[np.ndarray] = [np.zeros(1)] * self.n_stages
        psi_estimates = np.zeros(self.n_stages)
        optimal_rules = []
        Y_tilde = Y.copy()

        for k in range(self.n_stages - 1, -1, -1):
            A_k = A[k]
            m = len(A_k)
            X_k = _full_rank(np.column_stack([np.ones(m), X_stages[k]]))
            P_k = _full_rank(np.column_stack([np.ones(m), P_stages[k]]))

            # Propensity E[A_k | P_k]
            if self.propensity_model == "logit":
                A_hat = _logit_fit_predict(P_k, A_k, W)
            elif W is None:
                A_hat = P_k @ np.linalg.lstsq(P_k, A_k, rcond=None)[0]
            else:
                rw = np.sqrt(W)
                A_hat = (
                    P_k @ np.linalg.lstsq(P_k * rw[:, None], A_k * rw, rcond=None)[0]
                )

            # Blip gamma(H_k, a_k) = psi_k * a_k. G-estimation solves
            #   sum [X_k ; A_k - A_hat] (Y~ - X_k beta - psi_k A_k) = 0,
            # the estimating equations of R DTRreg(method = "gest")
            # (instrument matrix Hw, design Hd).
            # With effect modifiers V the blip is (psi_0 + psi_1'V) a_k:
            # the treatment columns become A_k [1, V] and their instruments
            # (A_k - A_hat) [1, V].
            B_k = np.ones((m, 1))
            if M_stages is not None and M_stages[k].shape[1] > 0:
                B_k = np.column_stack([B_k, M_stages[k]])
            q = B_k.shape[1]
            Hd = np.column_stack([X_k, A_k[:, None] * B_k])
            Hw = np.column_stack([X_k, (A_k - A_hat)[:, None] * B_k])
            if W is not None:
                Hw = Hw * W[:, None]
            try:
                est = np.linalg.solve(Hw.T @ Hd, Hw.T @ Y_tilde)
                coef_k = np.asarray(est[-q:], dtype=float)
            except np.linalg.LinAlgError:
                coef_k = np.full(q, np.nan)
            blip_k = B_k @ coef_k  # each row's effect of treating at stage k
            psi_k = float(np.average(blip_k, weights=W))
            coefs[k] = coef_k

            psi_estimates[k] = psi_k

            # Optimal rule: treat if blip > 0
            # For simple model: treat if psi_k > 0
            if q > 1 and np.nanmin(blip_k) < 0 < np.nanmax(blip_k):
                optimal_rules.append("Treat if blip > 0")
            elif psi_k > 0:
                optimal_rules.append("Always treat")
            elif psi_k < 0:
                optimal_rules.append("Never treat")
            else:
                optimal_rules.append("Indifferent")

            # De-blip: remove stage-k treatment effect. (DTRreg adds the
            # regret psi_k (a_opt - A_k); with a constant blip the two
            # pseudo-outcomes differ by a constant, which the intercept in
            # the earlier stage's treatment-free model absorbs.)
            Y_tilde = Y_tilde - blip_k * A_k

        self._last_coefs = coefs
        optimal_rules.reverse()  # Back to forward order
        return psi_estimates, optimal_rules


def _expand_stages(
    data: pd.DataFrame, stages: List[List[str]], treatments: List[str]
) -> Tuple[pd.DataFrame, List[List[str]]]:
    """Formula terms and categorical columns in the per-stage lists.

    A term may use the treatment of an earlier stage, which is history at
    this one; it cannot use the stage's own treatment.
    """
    from ..core._covariates import expand_covariate_list

    out: List[List[str]] = []
    for k, stage in enumerate(stages):
        if not isinstance(stage, (list, tuple)):
            return data, stages  # the estimator reports the malformed list
        own = treatments[k] if k < len(treatments) else None
        data, names, _ = expand_covariate_list(
            data, list(stage), function="g_estimation", treat=own
        )
        out.append(names)
    return data, out


def _full_rank(X: np.ndarray) -> np.ndarray:
    """``X`` without the columns that repeat earlier ones.

    A bootstrap sample can leave a rare indicator constant. The column then
    adds nothing to the model, whose fit does not depend on keeping it.
    """
    norms = np.linalg.norm(X, axis=0)
    scaled = X / np.where(norms > 0, norms, 1.0)
    if np.linalg.matrix_rank(scaled, tol=1e-9 * np.sqrt(X.shape[1])) == X.shape[1]:
        return X
    from ..panel.panel_reg import _independent_columns

    names = [str(j) for j in range(X.shape[1])]
    return X[:, [int(j) for j in _independent_columns(scaled, names)]]


def _logit_fit_predict(
    X: np.ndarray, a: np.ndarray, weights: Optional[np.ndarray] = None
) -> np.ndarray:
    """Unpenalised (weighted) logistic MLE by Newton-Raphson; returns the
    fitted P(A=1|X)."""
    beta = np.zeros(X.shape[1])
    w = np.ones(len(a)) if weights is None else weights
    for _ in range(100):
        p = 1.0 / (1.0 + np.exp(-(X @ beta)))
        W = w * p * (1 - p)
        info = (X * W[:, None]).T @ X
        try:
            step = np.linalg.solve(info, X.T @ (w * (a - p)))
        except np.linalg.LinAlgError:
            # the covariates separate the treatment in this sample: the
            # fitted probabilities have reached 0 / 1 for the rows concerned
            break
        beta = beta + step
        if np.max(np.abs(step)) < 1e-12:
            break
    return 1.0 / (1.0 + np.exp(-(X @ beta)))


CausalResult._CITATIONS["g_estimation"] = (
    "@incollection{robins2004optimal,\n"
    "  title={Optimal Structural Nested Models for Optimal Sequential "
    "Decisions},\n"
    "  author={Robins, James M},\n"
    "  booktitle={Proceedings of the Second Seattle Symposium in "
    "Biostatistics},\n"
    "  pages={189--326},\n"
    "  year={2004},\n"
    "  publisher={Springer}\n"
    "}"
)
