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
- Bracketed root search over α (scalar) or Gauss-Newton on the piecewise
  linear b̂(α) (multi-dim)
- Analytic (kernel) standard errors, or the pairs bootstrap
- Multiple quantiles in one call

Reference behaviour
-------------------
With one endogenous regressor and one instrument the estimate is the root
of the instrument's coefficient in the auxiliary quantile regression; it
reproduces that root computed with R ``quantreg::rq``
(tests/reference_parity/test_rd_iv_R_parity.py). With more instruments
than endogenous regressors the criterion here weights ``b(alpha)`` by the
identity, with each instrument in standard deviations. Stata's
``ivqregress iqr`` instead projects the endogenous regressor on the
instruments and the controls and uses that projection as the one
instrument; ``project=True`` does the same. The two estimates differ in a
finite sample and are both consistent. The analytic standard errors are
Stata's (tests/reference_parity/test_parts_m1_ivqreg_parity.py). (An
earlier version of this docstring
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
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._deferred import stats
from .._input_validation import check_columns
from ..core._label_guard import refuses_label_columns
from ..core._linalg import lstsq as _lstsq
from ..core._reframe import centred
from ..core._term_names import INTERCEPT, attach_term_aliases
from ..core._units import binary_scale
from ..core.results import EconometricResults
from ._ivqr_core import analytic_vcov, profile_fit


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
    project: bool = False,
    kernel: str = "epan",
    bwidth: Union[str, float] = "silverman",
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
        After the grid search, solve for ``α̂`` between the grid points.
        ``False`` reports the best grid point.
    bootstrap : int, default 0
        Number of pairs-bootstrap replications for standard errors.
        ``0`` reports the analytic ones, which need the density of the
        residuals at zero (``kernel``, ``bwidth``).
    alpha : float, default 0.05
        Significance level for confidence intervals.
    add_constant : bool, default True
    random_state : int, default 1234
    project : bool, default False
        Replace the instruments by the least-squares projection of ``endog``
        on them and the controls, as Stata's ``ivqregress iqr``. It changes
        nothing with as many instruments as endogenous regressors.
    kernel : str, default "epan"
        Kernel of the density in the analytic standard errors: ``"epan"``
        (Stata's default, the Epanechnikov kernel with unit variance),
        ``"epanechnikov"`` (Stata's ``epan2``), ``"gaussian"``,
        ``"biweight"``, ``"triangular"``, ``"uniform"``, ``"parzen"``,
        ``"triweight"`` or ``"cosine"``.
    bwidth : {"silverman", "hsheather", "bofinger"} or float
        Bandwidth of that density, in units of ``y`` when a number.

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

    With one instrument the auxiliary coefficient can cross zero more than
    once in a small sample. The middle crossing among those the grid shows
    is reported, and ``diagnostics["b_hat_at_alpha"]`` is zero there.

    .. versionchanged:: 1.62.0
        The search used to descend from the best grid point and could stop
        at a local minimum that does not solve the estimating equation. The
        default standard errors were NaN; they are now analytic.

    .. versionchanged:: 1.62.0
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

    if project and Z.shape[1] > D.shape[1]:
        W_all = np.column_stack([X, Z])
        Z = W_all @ _lstsq(W_all, D, rcond=None)[0]

    # The grid and the stopping rules are for variables of order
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
    # ... and near zero, the constant taking up the shift
    kd = D.shape[1]
    frame = centred(np.column_stack([D, X]))
    D, X = frame.Z[:, :kd], frame.Z[:, kd:]
    if add_constant:
        Z = centred(np.column_stack([Z, np.ones(n)])).Z[:, :-1]

    rows_out: List[Dict[str, Any]] = []

    for tq in taus:
        fit = profile_fit(Y, D, X, Z, tq, n_grid=n_grid, refine=refine)
        alpha_hat, b_final, beta_final, grid_vals, grid_crit = fit
        theta_unit = np.concatenate([alpha_unit, y_unit / x_unit])
        if verbose:
            shown = ", ".join(f"{v:.4f}" for v in alpha_hat * alpha_unit)
            print(f"τ={tq:.3f}  α̂={shown}  ‖b̂‖²={float(b_final @ b_final):.3e}")
        bw = None
        if not (bootstrap and bootstrap > 0):
            V, bw = analytic_vcov(
                Y,
                D,
                X,
                Z,
                alpha_hat,
                beta_final,
                tq,
                kernel=kernel,
                bwidth=bwidth if isinstance(bwidth, str) else bwidth / y_unit,
            )
            V = frame.vcov(V) * np.outer(theta_unit, theta_unit)
            bw = bw * y_unit
        theta_hat = frame.coef(np.concatenate([alpha_hat, beta_final])) * theta_unit
        alpha_hat, beta_final = theta_hat[:kd], theta_hat[kd:]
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
            boot = np.empty((bootstrap, len(theta_unit)))
            for b in range(bootstrap):
                idx = rng.integers(0, n, size=n)
                try:
                    rep = profile_fit(
                        Y[idx],
                        D[idx],
                        X[idx],
                        Z[idx],
                        tq,
                        n_grid=max(21, n_grid // 2),
                        refine=refine,
                    )
                    drawn = np.concatenate([rep.alpha, rep.beta])
                    boot[b] = frame.coef(drawn) * theta_unit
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
            kept = boot[np.isfinite(boot).all(axis=1)]
            V = (
                np.atleast_2d(np.cov(kept, rowvar=False))
                if len(kept) > 1
                else np.full((len(theta_unit), len(theta_unit)), np.nan)
            )
        se_theta = np.sqrt(np.diag(V))
        se_alpha = se_theta[: D.shape[1]]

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
        record["_vcov"] = V
        record["_bwidth"] = bw
        rows_out.append(record)

    if len(taus) == 1:
        # Return EconometricResults object
        r = rows_out[0]
        # Full parameter vector: [alpha | beta]
        alpha_hat = r["_alpha_hat"]
        beta_hat = r["_beta_hat"]
        names = endog_list + exog_names_with_const
        params = np.concatenate([alpha_hat, beta_hat])
        ses = np.sqrt(np.diag(r["_vcov"]))
        zstat = params / np.where(ses > 0, ses, np.nan)
        pvals = 2 * stats.norm.sf(np.abs(zstat))
        # reported as Intercept, endogenous, exogenous (the IV family's order)
        order = [nm for nm in names if nm == INTERCEPT] + [
            nm for nm in names if nm != INTERCEPT
        ]
        pos = [names.index(nm) for nm in order]
        names = order
        params, ses, zstat, pvals = params[pos], ses[pos], zstat[pos], pvals[pos]

        V = r["_vcov"][np.ix_(pos, pos)]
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
            "vce": "bootstrap" if bootstrap and bootstrap > 0 else "robust",
            "kernel": kernel,
            "bwidth": r["_bwidth"],
            "projected_instruments": bool(project),
            "_citation_key": "ivqreg",
        }
        data_info = {
            "n_obs": n,
            "n_endog": len(endog_list),
            "n_instruments": len(inst_list),
            "n_exog": len(exog_list),
            "endog_names": endog_list,
            "instrument_names": inst_list,
            "var_cov": V,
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
        r.pop("_vcov", None)
        r.pop("_bwidth", None)
    return pd.DataFrame(rows_out)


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
