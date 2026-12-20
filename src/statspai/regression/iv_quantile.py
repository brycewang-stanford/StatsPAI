"""
Instrumental-Variable Quantile Regression (IV-QR).

Implements the inverse-QR approach of Chernozhukov & Hansen (2005, 2006, 2008)
for estimating the τ-quantile effect of an endogenous treatment ``D`` on
``Y``, controlling for covariates ``X`` and using instruments ``Z``:

    Q_τ(Y | D, X) = D' α(τ) + X' β(τ)           [structural quantile]
    α̂(τ)  obtained by IQR profile over α:
        α̂(τ) = argmin_α  ‖ b̂(α, τ) ‖_{A(α)}
    where b̂(α, τ) is the coefficient on Z in the auxiliary quantile
    regression of  Y - D'α  on  [X, Z]  at quantile τ.

This "inverse QR" construction leverages the moment condition
    E[(τ - 1{Y ≤ D'α + X'β}) · Ψ] = 0,
which identifies α via the orthogonality of Z.

Capabilities
------------
- Scalar or multi-dimensional endogenous treatment
- Multiple instruments (over-identified models handled via GMM-style
  quadratic form in ``b``)
- Grid-search + local refinement over α (scalar) or BFGS over α
  (multi-dim)
- Bootstrap standard errors for α̂(τ) (pairs bootstrap)
- Multiple quantiles in one call

Reference behaviour
-------------------
With one endogenous regressor and one instrument the estimate is the root
of the instrument's coefficient in the auxiliary quantile regression; it
reproduces that root computed with R ``quantreg::rq``
(tests/reference_parity/test_rd_iv_R_parity.py). With more instruments
than endogenous regressors the criterion here weights ``b(alpha)`` by the
identity, with each instrument in standard deviations, whereas
Chernozhukov & Hansen weight it by the inverse of its
estimated covariance, so the over-identified estimates are a different
(consistent) member of the family. (An earlier version of this docstring
claimed agreement with Stata ``ivqreg2`` and "R's ``quantreg::ivqreg``";
``ivqreg2`` implements the Machado-Santos Silva moments estimator and
``quantreg`` has no ``ivqreg``.)

References
----------
Chernozhukov, V. & Hansen, C. (2005). "An IV Model of Quantile Treatment
Effects." *Econometrica*, 73(1), 245-261. [@chernozhukov2005model]

Chernozhukov, V. & Hansen, C. (2006). "Instrumental Quantile Regression
Inference for Structural and Treatment Effect Models." *Journal of
Econometrics*, 132(2), 491-525. [@chernozhukov2006instrumental]

Chernozhukov, V. & Hansen, C. (2008). "Instrumental Variable Quantile
Regression: A Robust Inference Approach." *Journal of Econometrics*,
142(1), 379-398. [@chernozhukov2008instrumental]
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import optimize, stats

from .._aliases import accepts_aliases
from .._input_validation import check_columns
from ..core._binary_scale import binary_scale
from ..core._label_guard import refuses_label_columns
from ..core._term_names import INTERCEPT, attach_term_aliases
from ..core.results import EconometricResults
from .quantile import _qreg_fit


@accepts_aliases(seed="random_state")
@refuses_label_columns("exog", "instruments")
def ivqreg(
    data: pd.DataFrame,
    y: str,
    endog: Union[str, List[str]],
    instruments: Union[str, List[str]],
    exog: Optional[List[str]] = None,
    tau: Union[float, List[float]] = 0.5,
    n_grid: int = 41,
    refine: bool = True,
    bootstrap: int = 0,
    alpha: float = 0.05,
    add_constant: bool = True,
    verbose: bool = False,
    random_state: int = 1234,
) -> Union[EconometricResults, pd.DataFrame]:
    """
    Instrumental-variable quantile regression (Chernozhukov-Hansen).

    Parameters
    ----------
    data : pd.DataFrame
    y : str
        Outcome variable.
    endog : str or list of str
        Endogenous regressor(s) ``D``.
    instruments : str or list of str
        Instrument(s) ``Z``. Must be at least as many as ``endog``.
    exog : list of str, optional
        Exogenous controls ``X`` (may be empty).
    tau : float or list of float, default 0.5
        Quantile(s) of interest in ``(0, 1)``.
    n_grid : int, default 41
        Grid resolution for the profile search over ``α`` (scalar case)
        — ignored when ``endog`` is multi-dimensional.
    refine : bool, default True
        After the grid search, refine ``α̂`` with a local optimizer.
    bootstrap : int, default 0
        Number of pairs-bootstrap replications for standard errors.
        ``0`` disables bootstrap; asymptotic rank-test inversion is not
        implemented in this MVP.
    alpha : float, default 0.05
        Significance level for confidence intervals.
    add_constant : bool, default True
    random_state : int, default 1234

    Returns
    -------
    EconometricResults
        For a scalar ``tau``.
    pd.DataFrame
        For a list of ``tau`` values (one row per quantile).

    Notes
    -----
    The search over the coefficient of ``D`` runs on rescaled data and is
    converted back, so the estimate does not depend on the units of any
    variable. With more instruments than endogenous regressors the search
    minimises the sum of squared instrument coefficients, each per standard
    deviation of its instrument.

    .. versionchanged:: 1.61.0
        The grid, the stopping rules and, with more instruments than
        endogenous regressors, the weight of each instrument depended on the
        units of the data. Over-identified estimates change at ordinary
        units too.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 150
    >>> qob1, qob2 = rng.normal(size=n), rng.normal(size=n)
    >>> age = rng.normal(40, 5, n)
    >>> race = rng.binomial(1, 0.3, n)
    >>> u = rng.normal(size=n)
    >>> education = 0.6 * qob1 + 0.4 * qob2 + 0.2 * (age - 40) + u + rng.normal(size=n)
    >>> wage = (1.0 + 0.5 * education + 0.1 * (age - 40)
    ...         - 0.3 * race + u + rng.normal(size=n))
    >>> df = pd.DataFrame({"wage": wage, "education": education,
    ...                    "qob1": qob1, "qob2": qob2, "age": age, "race": race})
    >>> res = sp.ivqreg(df, y='wage', endog='education',
    ...                 instruments=['qob1', 'qob2'],
    ...                 exog=['age', 'race'], tau=0.5)

    >>> # Multiple quantiles return a DataFrame (one row per tau):
    >>> out = sp.ivqreg(df, y='wage', endog='education',
    ...                 instruments=['qob1', 'qob2'],
    ...                 tau=[0.25, 0.5, 0.75])
    >>> isinstance(out, pd.DataFrame)
    True
    """
    # Normalize arguments
    taus = [tau] if isinstance(tau, (int, float)) else list(tau)
    endog_list = [endog] if isinstance(endog, str) else list(endog)
    inst_list = [instruments] if isinstance(instruments, str) else list(instruments)
    exog_list = list(exog) if exog else []

    check_columns(
        data,
        {
            "y": y,
            "endog": endog if isinstance(endog, str) else endog_list,
            "instruments": (instruments if isinstance(instruments, str) else inst_list),
            "exog": exog_list,
        },
        function="ivqreg",
    )
    if len(inst_list) < len(endog_list):
        raise ValueError(
            f"need at least {len(endog_list)} instruments for "
            f"{len(endog_list)} endogenous regressor(s), got {len(inst_list)}"
        )
    # Multi-dim endogenous + no bootstrap = no inference. Warn loudly.
    if len(endog_list) > 1 and (bootstrap is None or bootstrap <= 0):
        warnings.warn(
            f"ivqreg: endog has {len(endog_list)} dims but bootstrap=0 — "
            f"standard errors will be NaN. Set bootstrap>=200 (or use a "
            f"single endogenous variable) for inference.",
            UserWarning,
            stacklevel=2,
        )

    # Drop NA
    cols = [y] + endog_list + inst_list + exog_list
    clean = data[cols].dropna().copy().reset_index(drop=True)
    n = len(clean)
    Y = clean[y].values.astype(float)
    D = clean[endog_list].values.astype(float)  # (n, kd)
    Z = clean[inst_list].values.astype(float)  # (n, kz)
    X = clean[exog_list].values.astype(float) if exog_list else np.empty((n, 0))

    if add_constant:
        X = np.column_stack([np.ones(n), X])
        exog_names_with_const = [INTERCEPT] + exog_list
    else:
        exog_names_with_const = list(exog_list)

    # The grid, Brent's and BFGS's stopping rules are for variables of order
    # one. Powers of two are exact; with more instruments than endogenous
    # regressors the criterion adds coefficients of different instruments, so
    # there each instrument is put in standard deviations.
    y_unit = float(binary_scale(Y.std()))
    d_unit = binary_scale(D.std(axis=0))
    x_unit = binary_scale(np.sqrt((X**2).mean(axis=0)))
    z_sd = Z.std(axis=0)
    z_unit = (
        binary_scale(z_sd)
        if Z.shape[1] <= D.shape[1]
        else np.where(z_sd > 0, z_sd, 1.0)
    )
    Y, D, X, Z = Y / y_unit, D / d_unit, X / x_unit, Z / z_unit
    alpha_unit = y_unit / d_unit

    # Aux regressor matrix  W = [X | Z]
    W = np.column_stack([X, Z])

    rows_out: List[Dict[str, Any]] = []

    for tq in taus:
        alpha_hat, b_final, beta_final, grid_vals, grid_crit = _fit_ivqreg_one(
            Y,
            D,
            X,
            Z,
            W,
            tq,
            n_grid=n_grid,
            refine=refine,
            verbose=verbose,
            alpha_unit=alpha_unit,
        )
        alpha_hat = alpha_hat * alpha_unit
        beta_final = beta_final * y_unit / x_unit
        b_final = b_final * y_unit / z_unit
        if len(grid_vals):
            grid_vals = grid_vals * alpha_unit[0]
            # a squared coefficient; of standardised instruments if several
            per = float(z_unit[0]) if len(z_unit) == 1 else 1.0
            grid_crit = grid_crit * (y_unit / per) ** 2

        # Bootstrap SEs
        n_boot_failed = 0
        if bootstrap and bootstrap > 0:
            rng = np.random.default_rng(random_state)
            kd = D.shape[1]
            boot = np.empty((bootstrap, kd))
            for b in range(bootstrap):
                idx = rng.integers(0, n, size=n)
                try:
                    alpha_b, *_ = _fit_ivqreg_one(
                        Y[idx],
                        D[idx],
                        X[idx],
                        Z[idx],
                        np.column_stack([X[idx], Z[idx]]),
                        tq,
                        n_grid=max(21, n_grid // 2),
                        refine=refine,
                        verbose=False,
                    )
                    boot[b] = alpha_b * alpha_unit
                except Exception:
                    boot[b] = np.nan
                    n_boot_failed += 1
            if n_boot_failed > bootstrap * 0.1:
                warnings.warn(
                    f"ivqreg: {n_boot_failed}/{bootstrap} bootstrap replicates "
                    f"failed at τ={tq:.3f}. SEs may be unreliable.",
                    UserWarning,
                    stacklevel=2,
                )
            se_alpha = np.nanstd(boot, axis=0, ddof=1)
        else:
            se_alpha = np.full(D.shape[1], np.nan)

        # Assemble per-τ output
        zcrit = stats.norm.ppf(1 - alpha / 2)
        t_stat = alpha_hat / np.where(se_alpha > 0, se_alpha, np.nan)
        pval = 2 * stats.norm.sf(np.abs(t_stat))
        ci_lo = alpha_hat - zcrit * se_alpha
        ci_hi = alpha_hat + zcrit * se_alpha

        record: Dict[str, Any] = {"tau": tq}
        for j, name in enumerate(endog_list):
            record[f"{name}_coef"] = alpha_hat[j]
            record[f"{name}_se"] = se_alpha[j]
            record[f"{name}_z"] = t_stat[j]
            record[f"{name}_pvalue"] = pval[j]
            record[f"{name}_ci_lo"] = ci_lo[j]
            record[f"{name}_ci_hi"] = ci_hi[j]
        record["_alpha_hat"] = alpha_hat
        record["_beta_hat"] = beta_final
        record["_b_hat"] = b_final
        rows_out.append(record)

    if len(taus) == 1:
        # Return EconometricResults object
        r = rows_out[0]
        kd = len(endog_list)
        # Full parameter vector: [alpha | beta]
        alpha_hat = r["_alpha_hat"]
        beta_hat = r["_beta_hat"]
        names = endog_list + exog_names_with_const
        params = np.concatenate([alpha_hat, beta_hat])
        ses = np.concatenate(
            [
                [r[f"{nm}_se"] for nm in endog_list],
                np.full(len(beta_hat), np.nan),  # QR SEs for β not computed
            ]
        )
        zstat = params / np.where(ses > 0, ses, np.nan)
        pvals = 2 * stats.norm.sf(np.abs(zstat))
        # reported as Intercept, endogenous, exogenous (the IV family's order)
        order = [nm for nm in names if nm == INTERCEPT] + [
            nm for nm in names if nm != INTERCEPT
        ]
        pos = [names.index(nm) for nm in order]
        names = order
        params, ses, zstat, pvals = params[pos], ses[pos], zstat[pos], pvals[pos]

        params_s = pd.Series(params, index=names)
        se_s = pd.Series(ses, index=names)

        zcrit = stats.norm.ppf(1 - alpha / 2)
        ci_lo_s = pd.Series(params - zcrit * ses, index=names)
        ci_hi_s = pd.Series(params + zcrit * ses, index=names)

        model_info = {
            "model_type": "IV Quantile Regression",
            "method": "Chernozhukov-Hansen inverse-QR profile",
            "tau": float(taus[0]),
            "n_grid": n_grid,
            "refine": refine,
            "bootstrap_reps": int(bootstrap),
            "_citation_key": "ivqreg",
        }
        data_info = {
            "n_obs": n,
            "n_endog": len(endog_list),
            "n_instruments": len(inst_list),
            "n_exog": len(exog_list),
            "endog_names": endog_list,
            "instrument_names": inst_list,
        }
        diagnostics = {
            "ci_lower": ci_lo_s,
            "ci_upper": ci_hi_s,
            "z": pd.Series(zstat, index=names),
            "pvalue": pd.Series(pvals, index=names),
            "b_hat_at_alpha": r["_b_hat"],
            "grid_alpha": grid_vals,
            "grid_criterion": grid_crit,
        }

        model_info["alpha"] = alpha
        return attach_term_aliases(
            EconometricResults(
                params=params_s,
                std_errors=se_s,
                model_info=model_info,
                data_info=data_info,
                diagnostics=diagnostics,
            ),
            {"const": INTERCEPT},
            "sp.ivqreg",
        )

    # Multi-τ: return tidy DataFrame
    for r in rows_out:
        r.pop("_alpha_hat", None)
        r.pop("_beta_hat", None)
        r.pop("_b_hat", None)
    return pd.DataFrame(rows_out)


# ---------------------------------------------------------------------------
# Core profile fit
# ---------------------------------------------------------------------------


def _fit_ivqreg_one(
    Y: np.ndarray,
    D: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    W: np.ndarray,
    tau: float,
    n_grid: int = 41,
    refine: bool = True,
    verbose: bool = False,
    alpha_unit: Union[float, np.ndarray] = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Single-τ profile fit returning  (α̂, b̂, β̂, grid_α, grid_crit).

    Scalar ``D`` uses an explicit grid+refine search; vector ``D`` uses
    BFGS on the quadratic criterion directly. The arrays are expected with
    a spread of order one; ``alpha_unit`` only converts what is printed.
    """
    n, kd = D.shape
    kx = X.shape[1]

    def profile_crit(alpha_vec: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        """Quadratic criterion in b̂(α) at quantile τ."""
        Y_tilde = Y - D @ alpha_vec
        coef = _qreg_fit(Y_tilde, W, tau)  # (kx + kz,)
        b_hat = coef[kx:]
        # Identity weighting. Chernozhukov-Hansen weight by the inverse of
        # b_hat's covariance; the two coincide only when the model is
        # just identified (see the module docstring).
        crit = float(b_hat @ b_hat)
        return crit, coef, b_hat

    # Scalar case — grid then refine
    if kd == 1:
        # Rough scaling of α: regress D on [X, Z] OLS for a reasonable centre
        try:
            # Coefficient on D proxy: regress Y on D with X,Z partialled out
            X_all = np.column_stack([X, Z])
            # residual maker applied to the two vectors, never formed: the
            # n x n projection is 320 GB at n = 200,000
            XtX_inv = np.linalg.pinv(X_all.T @ X_all)
            Y_p = Y - X_all @ (XtX_inv @ (X_all.T @ Y))
            D_p = D[:, 0] - X_all @ (XtX_inv @ (X_all.T @ D[:, 0]))
            slope = float(D_p @ Y_p / (D_p @ D_p + 1e-12))
        except Exception as exc:
            from ..core._fallback import warn_fallback

            warn_fallback(
                "ivqreg starting slope for the alpha grid",
                exc,
                "centring the search grid at zero",
            )
            slope = 0.0
        lo = slope - 5.0 * (abs(slope) + 1.0)
        hi = slope + 5.0 * (abs(slope) + 1.0)
        grid = np.linspace(lo, hi, n_grid)
        crits = np.empty(n_grid)
        best = None
        for i, a in enumerate(grid):
            c, coef, b = profile_crit(np.array([a]))
            crits[i] = c
            if best is None or c < best[0]:
                best = (c, coef, b, a)
        if best is None:
            raise RuntimeError(
                "ivqreg profile search did not evaluate any grid points."
            )
        alpha_hat = np.array([best[3]])
        coef_hat = best[1]
        b_hat = best[2]

        if refine:
            try:
                res = optimize.minimize_scalar(
                    lambda a: profile_crit(np.array([a]))[0],
                    bracket=(
                        best[3] - (hi - lo) / (n_grid - 1),
                        best[3],
                        best[3] + (hi - lo) / (n_grid - 1),
                    ),
                    method="brent",
                    options={"xtol": 1e-6, "maxiter": 100},
                )
                c_ref, coef_ref, b_ref = profile_crit(np.array([res.x]))
                if c_ref <= best[0]:
                    alpha_hat = np.array([float(res.x)])
                    coef_hat = coef_ref
                    b_hat = b_ref
            except Exception as exc:
                shown = float((best[3] * np.atleast_1d(alpha_unit))[0])
                warnings.warn(
                    "ivqreg: Brent refinement of the profile objective "
                    f"failed ({exc!r}); keeping the grid-search optimum "
                    f"α̂={shown:.6g} (valid, but not locally refined).",
                    stacklevel=2,
                )

        beta_hat = coef_hat[:kx]
        if verbose:
            print(
                f"τ={tau:.3f}  α̂={(alpha_hat * alpha_unit)[0]:.4f}  "
                f"‖b̂‖²={float(b_hat @ b_hat):.3e}"
            )
        return alpha_hat, b_hat, beta_hat, grid, crits

    # Multi-dim D — use BFGS directly
    a0 = np.zeros(kd)
    res = optimize.minimize(
        lambda a: profile_crit(a)[0],
        a0,
        method="BFGS",
        options={"gtol": 1e-6, "maxiter": 200},
    )
    alpha_hat = res.x
    _, coef_hat, b_hat = profile_crit(alpha_hat)
    beta_hat = coef_hat[:kx]
    return alpha_hat, b_hat, beta_hat, np.array([]), np.array([])


# ---------------------------------------------------------------------------
# Citation
# ---------------------------------------------------------------------------

try:
    citations = getattr(EconometricResults, "_CITATIONS", None)
    if isinstance(citations, dict):
        citations["ivqreg"] = (
            "@article{chernozhukov2008instrumental,\n"
            "  title={Instrumental Variable Quantile Regression: "
            "A Robust Inference Approach},\n"
            "  author={Chernozhukov, Victor and Hansen, Christian},\n"
            "  journal={Journal of Econometrics},\n"
            "  volume={142},\n"
            "  number={1},\n"
            "  pages={379--398},\n"
            "  year={2008}\n"
            "}"
        )
except Exception:
    pass
