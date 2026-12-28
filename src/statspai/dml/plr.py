"""
Partially Linear Regression (PLR) model for DML.

Model: ``Y = theta * D + g(X) + eps``, ``D = m(X) + v``.

Neyman-orthogonal score:
    psi(W; theta, g, m) = (Y - g(X) - theta*(D - m(X))) * (D - m(X))

Closed-form DML2 (pooled-moment) estimator (unweighted):
    theta = sum( y_tilde * d_tilde ) / sum( d_tilde * d_tilde )
    y_tilde = Y - g_hat(X),  d_tilde = D - m_hat(X).

Weighted variant (with sample_weight w_i):
    theta = sum( w * y_tilde * d_tilde ) / sum( w * d_tilde² )
    Var(theta) = sum( w² * psi_score² ) / ( sum(w * d_tilde²) )²
where psi_score_i = (y_tilde_i - theta * d_tilde_i) * d_tilde_i.
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np

from ._base import _DoubleMLBase
from ._stacking import ShortStack, crossfit_short_stack


class DoubleMLPLR(_DoubleMLBase):
    """Partially linear regression DML (continuous or binary D, no IV).

    Direct entry point for the partially linear model
    ``Y = theta * D + g(X) + eps``. Usually reached through the
    dispatcher ``sp.dml(..., model='plr')``; the class is exposed for
    callers who want to construct the estimator explicitly.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> x1 = rng.normal(size=n)
    >>> x2 = rng.normal(size=n)
    >>> d = 0.5 * x1 + rng.normal(size=n)
    >>> y = 1.5 * d + x1 + 0.5 * x2 + rng.normal(size=n)
    >>> df = pd.DataFrame({"y": y, "d": d, "x1": x1, "x2": x2})
    >>> est = sp.DoubleMLPLR(
    ...     df, y="y", treat="d", covariates=["x1", "x2"], n_folds=3,
    ... )
    >>> res = est.fit()
    >>> bool(np.isfinite(res.estimate))
    True
    """

    _MODEL_TAG = "PLR"
    #: The PLR parameter theta in Y = theta*D + g(X) + e. It equals the ATE
    #: only under a constant effect; with heterogeneous effects it is a
    #: variance-weighted average, and with a continuous D it is a partial
    #: coefficient. Labelled "ATE" before 1.32.0.
    _ESTIMAND = "theta"
    _REQUIRES_INSTRUMENT = False
    _ML_M_TARGET_BINARY = False  # PLR is agnostic to D type
    _SUPPORTS_SAMPLE_WEIGHT = True
    # DoubleML-compatible score variants. 'partialling out' (default)
    # reproduces the historical StatsPAI estimator bit-for-bit. 'IV-type'
    # is the score of Chernozhukov et al. (2018, eq. 4.4) as DoubleML
    # implements it: psi = (Y - D*theta - g(X)) * (D - m(X)) with a THIRD
    # nuisance g(X) = E[Y - theta~ D | X], where theta~ is the preliminary
    # partialling-out estimate on the same partition and g is cross-fitted
    # with a clone of the outcome learner on the adjusted outcome
    # Y - theta~ D. Before 1.29.0 the option substituted l(X) = E[Y|X] for
    # g(X) while keeping the IV-type denominator Sum v*D; that variant is
    # unbiased at the truth but not Neyman-orthogonal in m, and it agreed
    # with neither DoubleML port (0.40 s.e. off on the ML4CI benchmark).
    _VALID_SCORES = {"partialling out", "IV-type"}
    _DEFAULT_SCORE = "partialling out"

    _SUPPORTS_STACKING = True

    # Since 1.45 an unset PLR nuisance is short stacking over the roster
    # of sp.dml_model_averaging; 'gbm' builds the earlier default.
    def _default_ml_g(self) -> Any:
        from ._stacking import as_short_stack

        return as_short_stack("stack", "ml_g")

    def _default_ml_m(self) -> Any:
        from ._stacking import as_short_stack

        return as_short_stack("stack", "ml_m")

    def _oof_nuisance(
        self,
        learner: Any,
        X: np.ndarray,
        target: np.ndarray,
        splits: List[Tuple[np.ndarray, np.ndarray]],
        sample_weight: Optional[np.ndarray],
        name: str,
    ) -> np.ndarray:
        """Out-of-fold conditional mean of ``target``; a ``ShortStack`` is
        cross-fitted candidate by candidate and combined, and its weights
        are kept for ``model_info['stacking'][name]``."""
        role = "ml_m" if name == "ml_m" else "ml_g"

        def crossfit(one: Any) -> np.ndarray:
            out = np.zeros(len(target), dtype=float)
            for train_idx, test_idx in splits:
                w_train = None if sample_weight is None else sample_weight[train_idx]
                fitted = self._fit_weighted(
                    one, X[train_idx], target[train_idx], w_train
                )
                out[test_idx] = self._predict_nuisance(
                    fitted, X[test_idx], target, role
                )
            return out

        if not isinstance(learner, ShortStack):
            return crossfit(learner)
        stacked, info = crossfit_short_stack(learner, crossfit, target, sample_weight)
        self._last_rep_stack[name] = info
        return stacked

    def _fit_one_rep(
        self,
        Y: np.ndarray,
        D: np.ndarray,
        X: np.ndarray,
        Z: np.ndarray,
        n: int,
        rng_seed: int,
        sample_weight: Optional[np.ndarray] = None,
        fold_indices: Optional[np.ndarray] = None,
    ) -> Tuple[float, float]:
        splits = self._make_splits(X, rng_seed=rng_seed, fold_indices=fold_indices)
        y_resid: np.ndarray = np.zeros(n, dtype=float)
        d_resid: np.ndarray = np.zeros(n, dtype=float)
        stacked = isinstance(self.ml_g, ShortStack) or isinstance(self.ml_m, ShortStack)

        if stacked:
            # A roster for either nuisance: each is cross-fitted on its own,
            # candidate by candidate, on this partition (_stacking.py).
            y_resid = Y - self._oof_nuisance(
                self.ml_g, X, Y, splits, sample_weight, "ml_g"
            )
            d_resid = D - self._oof_nuisance(
                self.ml_m, X, D, splits, sample_weight, "ml_m"
            )
        else:
            for train_idx, test_idx in splits:
                w_train = (
                    sample_weight[train_idx] if sample_weight is not None else None
                )
                ml_g = self._fit_weighted(
                    self.ml_g, X[train_idx], Y[train_idx], w_train
                )
                y_resid[test_idx] = Y[test_idx] - self._predict_nuisance(
                    ml_g, X[test_idx], Y, "ml_g"
                )

                ml_m = self._fit_weighted(
                    self.ml_m, X[train_idx], D[train_idx], w_train
                )
                d_resid[test_idx] = D[test_idx] - self._predict_nuisance(
                    ml_m, X[test_idx], D, "ml_m"
                )

        if self.score == "IV-type":
            # DoubleML IV-type PLR score (Chernozhukov et al. 2018, eq. 4.4;
            # doubleml.plm.DoubleMLPLR._nuisance_est). Three nuisances:
            # l(X) = E[Y|X] and m(X) = E[D|X] give the preliminary
            # partialling-out estimate theta~; g(X) = E[Y - theta~ D | X] is
            # then cross-fitted on the SAME splits and enters the score as
            #     psi_a = -(D - m) * D,   psi_b = (D - m) * (Y - g).
            # With a linear smoother for all three nuisances this coincides
            # exactly with partialling out (the identity is proved and
            # verified in the ML4CI companion paper); with a regularised or
            # nonlinear learner it is a distinct, Neyman-orthogonal
            # estimator.
            if sample_weight is not None:
                from statspai.exceptions import MethodIncompatibility

                raise MethodIncompatibility(
                    "dml.plr: score='IV-type' does not support sample_weight; "
                    "use score='partialling out' (the default) for weighted PLR."
                )
            denom0 = float(np.sum(d_resid * d_resid))
            if denom0 < 1e-12:
                raise RuntimeError(  # pragma: no cover
                    "PLR IV-type preliminary denominator ≈ 0; check covariate "
                    "informativeness."
                )
            theta_initial = float(np.sum(d_resid * y_resid) / denom0)
            y_adj = Y - theta_initial * D
            g_hat = np.zeros(n, dtype=float)
            if isinstance(self.ml_g, ShortStack):
                # g is one more conditional mean, stacked like the others
                # with its own weights (reported as ``ml_g_iv``).
                g_hat = self._oof_nuisance(self.ml_g, X, y_adj, splits, None, "ml_g_iv")
            else:
                for train_idx, test_idx in splits:
                    ml_g2 = self._fit_weighted(
                        self.ml_g, X[train_idx], y_adj[train_idx], None
                    )
                    g_hat[test_idx] = ml_g2.predict(X[test_idx])
            psi_a = -d_resid * D
            psi_b = d_resid * (Y - g_hat)
            mean_a = float(np.mean(psi_a))
            if abs(mean_a) < 1e-12:
                raise RuntimeError(  # pragma: no cover
                    "PLR IV-type denominator ≈ 0; check covariate "
                    "informativeness or treatment overlap."
                )
            theta = float(-np.mean(psi_b) / mean_a)
            psi_score = psi_a * theta + psi_b
            se = float(np.sqrt(np.mean(psi_score**2) / (mean_a**2) / n))
        elif sample_weight is None:
            denom = float(np.sum(d_resid * d_resid))
            if denom < 1e-12:
                raise RuntimeError(  # pragma: no cover
                    "PLR denominator ≈ 0; check covariate informativeness."
                )
            theta = float(np.sum(d_resid * y_resid) / denom)
            psi_inner = y_resid - theta * d_resid
            psi_score = psi_inner * d_resid
            J = -np.mean(d_resid**2)
            sigma2 = float(np.mean(psi_score**2))
            se = float(np.sqrt(sigma2 / (J**2 * n))) if abs(J) > 1e-10 else 0.0
        else:
            w: np.ndarray = sample_weight
            denom = float(np.sum(w * d_resid * d_resid))
            if denom < 1e-12:
                raise RuntimeError(  # pragma: no cover
                    "PLR weighted denominator ≈ 0; check covariate "
                    "informativeness or weight distribution."
                )
            theta = float(np.sum(w * d_resid * y_resid) / denom)
            psi_inner = y_resid - theta * d_resid
            psi_score = psi_inner * d_resid
            # Z-estimator sandwich variance for a weighted moment:
            #     M(θ) = (1/W) Σ w_i ψ_score_i,   W = Σ w_i
            # Var(θ̂) = ( Σ w_i² ψ_score_i² ) / ( Σ w_i d_resid_i² )²
            num = float(np.sum((w**2) * (psi_score**2)))
            se = float(np.sqrt(num)) / abs(denom) if denom != 0 else 0.0

        # Linear score elements (DoubleML convention, theta = -sum psi_b /
        # sum psi_a) for the cluster-robust recomputation in the base class.
        self._last_rep_score = {
            "psi_a": psi_a if self.score == "IV-type" else -(d_resid**2),
            "psi_b": psi_b if self.score == "IV-type" else d_resid * y_resid,
            "splits": splits,
            "weights": sample_weight,
        }
        # Omitted-variable-bias elements (sp.dml_sensitivity). The outcome
        # residual is (a - theta*b)^2, left in two parts because the base
        # class may replace theta by the cluster-weighted solution.
        if sample_weight is None:
            if self.score == "IV-type":
                sens_a, sens_b = Y - g_hat, D
            else:
                sens_a, sens_b = y_resid, d_resid
            self._last_rep_sens = {"a": sens_a, "b": sens_b, "treat_resid": d_resid}

        # Diagnostics: residual scales, partial correlation, and a crude
        # within-R² for each nuisance — analogous to the panel_dml
        # diagnostics block. These help users sanity-check that the ML
        # nuisances are doing useful residualisation. We use *unweighted*
        # second moments so the numbers are comparable across calls
        # regardless of weight scale.
        var_y = float(np.var(Y))
        var_d = float(np.var(D))
        self._last_rep_diagnostics = {
            "y_resid_std": float(np.std(y_resid)),
            "d_resid_std": float(np.std(d_resid)),
            "partial_corr_yd": (
                float(np.corrcoef(y_resid, d_resid)[0, 1])
                if (np.std(y_resid) > 0 and np.std(d_resid) > 0)
                else 0.0
            ),
            "ml_g_within_r2": (
                1.0 - float(np.var(y_resid) / var_y) if var_y > 0 else 0.0
            ),
            "ml_m_within_r2": (
                1.0 - float(np.var(d_resid) / var_d) if var_d > 0 else 0.0
            ),
            "weighted": sample_weight is not None,
        }
        # Stash residuals for downstream sensitivity / diagnostics. The
        # base class will copy these onto the CausalResult.model_info.
        self._last_rep_residuals = {
            "y_resid": y_resid,
            "d_resid": d_resid,
        }
        if not self._is_twoway():
            # The partition behind them, so that dml_diagnostics can fit its
            # benchmark on the same training rows.
            fold = np.empty(n, dtype=np.int32)
            for k, (_, test_idx) in enumerate(splits):
                fold[test_idx] = k
            self._last_rep_residuals["fold"] = fold
        # Out-of-fold record for store_oof=True (_residual_retention.py).
        self._last_rep_oof = {"y_resid": y_resid, "d_resid": d_resid}
        if self.score == "IV-type":
            self._last_rep_oof["g_hat"] = g_hat
        return theta, se
