"""
Interactive IV Model (IIVM) for DML.

Binary D, binary Z. Estimates LATE (compliers) via the Neyman-orthogonal
ratio of two doubly-robust scores:

    psi_a = g(1, X) - g(0, X)
            + Z*(Y - g(1, X))/m(X)
            - (1-Z)*(Y - g(0, X))/(1 - m(X))

    psi_b = r(1, X) - r(0, X)
            + Z*(D - r(1, X))/m(X)
            - (1-Z)*(D - r(0, X))/(1 - m(X))

    theta_LATE = E[psi_a] / E[psi_b]

where g(z, X) = E[Y|Z=z, X], r(z, X) = E[D|Z=z, X], m(X) = P(Z=1|X).
Weighted variant (with sample_weight w_i):

    theta_LATE,w = E_w[psi_a] / E_w[psi_b]
    Var(theta_w) = sum(w_i^2 * (psi_a_i - theta_w * psi_b_i)^2)
                   / (sum(w_i * psi_b_i)^2)

where E_w denotes the empirical weighted mean under the supplied sample
weights.

Folds are stratified by Z so each training fold contains both arms of
the instrument; fitting g(z, X) on an empty subgroup would otherwise
silently fall back to zero and bias every test-fold influence-function
contribution.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

from ..core._learners import proba_or_predict
from ._base import _DoubleMLBase


class DoubleMLIIVM(_DoubleMLBase):
    """Interactive IV DML — binary D, binary Z, LATE via Wald.

    Direct entry point for the interactive IV model with a binary
    treatment and binary instrument; estimates the LATE (complier
    effect) via the Neyman-orthogonal ratio of two doubly-robust
    scores. Usually reached through ``sp.dml(..., model='iivm')``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> x1 = rng.normal(size=n)
    >>> x2 = rng.normal(size=n)
    >>> z = rng.integers(0, 2, size=n)
    >>> d = ((0.6 * z + 0.3 * x1 + rng.normal(size=n)) > 0.3).astype(int)
    >>> y = 1.0 * d + x1 + 0.5 * x2 + rng.normal(size=n)
    >>> df = pd.DataFrame({"y": y, "d": d, "z": z, "x1": x1, "x2": x2})
    >>> est = sp.DoubleMLIIVM(
    ...     df, y="y", treat="d", covariates=["x1", "x2"],
    ...     instrument="z", n_folds=3,
    ... )
    >>> res = est.fit()
    >>> bool(np.isfinite(res.estimate))
    True
    """

    _MODEL_TAG = "IIVM"
    _ESTIMAND = "LATE"
    _REQUIRES_INSTRUMENT = True
    # IIVM ml_m models the *instrument* propensity P(Z=1|X), not D.
    # ml_r models compliance r(z, X) = P(D=1|Z=z, X). Both targets are
    # binary so both default to classifiers.
    _ML_M_TARGET_BINARY = True
    _ML_R_TARGET_BINARY = True
    _SUPPORTS_SAMPLE_WEIGHT = True
    # IIVM has a single (LATE) score but honours the IPW knobs:
    # trimming_threshold sets the symmetric instrument-propensity clip
    # and normalize_ipw self-normalizes the IPW weights (DoubleML IIVM).
    # Defaults (0.01 clip, no normalization) preserve historical output.
    _VALID_SCORES = {"LATE"}
    _DEFAULT_SCORE = "LATE"
    _USES_IPW = True
    # Instrument-propensity clip default — superseded by
    # ``self.trimming_threshold`` (same 0.01 value) at fit time; kept for
    # backwards-compatible documentation of the historical clip.
    _PSCORE_CLIP_LO = 0.01
    _PSCORE_CLIP_HI = 0.99
    # First-stage compliance probabilities r1, r0 do NOT appear in a
    # denominator of the score, so they are only kept inside [0, 1]. An
    # interior clip (1e-4 until 1.43.1) moved an exact 0 or 1 -- one-sided
    # non-compliance, where nobody without the instrument takes the
    # treatment, has r0 = 0 -- and with it the estimate (4e-6 relative on
    # the 401(k) data against DoubleML's subgroups= handling).
    _COMPLIANCE_CLIP_LO = 0.0
    _COMPLIANCE_CLIP_HI = 1.0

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
        if not set(np.unique(Z)).issubset({0, 1}):
            raise ValueError(
                "model='iivm' requires a binary (0/1) instrument Z. "
                "For continuous instruments use model='pliv'."
            )
        if not set(np.unique(D)).issubset({0, 1}):
            raise ValueError(
                "model='iivm' requires a binary (0/1) treatment D. "
                "For continuous treatments use model='pliv'."
            )
        # Identification requires variation in both Z AND D. Without
        # variation in D the LATE is trivially non-identified and the
        # nuisance regressions blow up; we'd rather fail loud here
        # than return a giant-SE garbage estimate from near-zero
        # first-stage compliance.
        if len(np.unique(Z)) < 2:
            raise ValueError(
                "model='iivm' requires variation in Z (saw a single value). "
                "The instrument must take both 0 and 1 in the data."
            )
        if len(np.unique(D)) < 2:
            raise ValueError(
                "model='iivm' requires variation in D (saw a single value). "
                "The treatment must take both 0 and 1 — with no compliance "
                "variation, LATE is not identified."
            )
        # StratifiedKFold needs n_folds ≤ min class count in the
        # stratification variable (Z here).
        nZ0, nZ1 = int(np.sum(Z == 0)), int(np.sum(Z == 1))
        if min(nZ0, nZ1) < self.n_folds:
            raise ValueError(  # pragma: no cover
                f"model='iivm' with n_folds={self.n_folds} requires at least "
                f"n_folds rows under each instrument arm; got "
                f"n(Z=0)={nZ0}, n(Z=1)={nZ1}. Reduce n_folds or check "
                f"instrument balance."
            )

        splits = self._make_splits(
            X, rng_seed=rng_seed, fold_indices=fold_indices, stratify=Z
        )
        if sample_weight is None:
            w_full: Optional[np.ndarray] = None
        else:
            w_arr = np.asarray(sample_weight, dtype=float)
            # Classifiers with regularisation can react to a pure scale
            # change in sample_weight. Normalise to mean 1 so w and c*w
            # define the same weighted empirical measure in practice.
            w_full = w_arr * (len(w_arr) / float(np.sum(w_arr)))
        g1: np.ndarray = np.zeros(n, dtype=float)
        g0: np.ndarray = np.zeros(n, dtype=float)
        r1: np.ndarray = np.zeros(n, dtype=float)
        r0: np.ndarray = np.zeros(n, dtype=float)
        m_hat: np.ndarray = np.zeros(n, dtype=float)
        n_fallback_g1 = 0
        n_fallback_g0 = 0
        n_fallback_r1 = 0
        n_fallback_r0 = 0

        for train_idx, test_idx in splits:
            X_tr, X_te = X[train_idx], X[test_idx]
            Y_tr, Z_tr, D_tr = Y[train_idx], Z[train_idx], D[train_idx]
            w_tr = w_full[train_idx] if w_full is not None else None

            # g(1, X), g(0, X) — outcome under each Z arm
            mask_z1 = Z_tr == 1
            mask_z0 = Z_tr == 0
            g1[test_idx], used_fb_g1 = self._fit_predict_subgroup(
                self.ml_g,
                X_tr[mask_z1],
                Y_tr[mask_z1],
                X_te,
                fallback_y=Y_tr[mask_z1],
                weights_sub=w_tr[mask_z1] if w_tr is not None else None,
                arm_label="Z=1 outcome g(1, X)",
            )
            g0[test_idx], used_fb_g0 = self._fit_predict_subgroup(
                self.ml_g,
                X_tr[mask_z0],
                Y_tr[mask_z0],
                X_te,
                fallback_y=Y_tr[mask_z0],
                weights_sub=w_tr[mask_z0] if w_tr is not None else None,
                arm_label="Z=0 outcome g(0, X)",
            )

            # r(z, X) = P(D=1 | Z=z, X) — first-stage compliance
            r1[test_idx], used_fb_r1 = self._fit_predict_classifier(
                self.ml_r,
                X_tr[mask_z1],
                D_tr[mask_z1],
                X_te,
                weights_sub=w_tr[mask_z1] if w_tr is not None else None,
                arm_label="Z=1 first-stage r(1, X)",
            )
            r0[test_idx], used_fb_r0 = self._fit_predict_classifier(
                self.ml_r,
                X_tr[mask_z0],
                D_tr[mask_z0],
                X_te,
                weights_sub=w_tr[mask_z0] if w_tr is not None else None,
                arm_label="Z=0 first-stage r(0, X)",
            )
            n_fallback_g1 += int(used_fb_g1)
            n_fallback_g0 += int(used_fb_g0)
            n_fallback_r1 += int(used_fb_r1)
            n_fallback_r0 += int(used_fb_r0)

            # m(X) = P(Z=1 | X) — instrument propensity
            ml_m = self._fit_weighted(self.ml_m, X_tr, Z_tr, w_tr)
            m_hat[test_idx] = proba_or_predict(
                ml_m, X_te, context="dml(model='iivm') ml_m"
            )

        lo, hi = self.trimming_threshold, 1.0 - self.trimming_threshold
        m_hat_raw = m_hat.copy()
        m_hat = np.clip(m_hat, lo, hi)
        # Optional self-normalization of the IPW weights: m_hat = P(Z = 1 | X)
        # weights the instrument arms, so the weights are normalized over Z.
        # Through 1.61 the treatment D stood here, as in DoubleML for Python
        # until its 0.11.4 / 0.11.5 fix; that rescales weights the score does
        # not use and moved the LATE (0.63 for 0.97 on dml_options_data.csv).
        if self.normalize_ipw:
            mean_t1 = float(np.mean(Z / m_hat))
            mean_t0 = float(np.mean((1.0 - Z) / (1.0 - m_hat)))
            m_hat = Z * (m_hat * mean_t1) + (1.0 - Z) * (1.0 - (1.0 - m_hat) * mean_t0)
        r1 = np.clip(r1, self._COMPLIANCE_CLIP_LO, self._COMPLIANCE_CLIP_HI)
        r0 = np.clip(r0, self._COMPLIANCE_CLIP_LO, self._COMPLIANCE_CLIP_HI)

        psi_a = g1 - g0 + Z * (Y - g1) / m_hat - (1 - Z) * (Y - g0) / (1 - m_hat)
        psi_b = r1 - r0 + Z * (D - r1) / m_hat - (1 - Z) * (D - r0) / (1 - m_hat)

        if w_full is None:
            w: np.ndarray = np.ones(n, dtype=float)
            W = float(n)
        else:
            w = w_full
            W = float(np.sum(w))
        num = float(np.sum(w * psi_a) / W)
        den = float(np.sum(w * psi_b) / W)
        if abs(den) < 1e-6:
            raise RuntimeError(  # pragma: no cover
                f"Degenerate IIVM first stage: E[psi_b] ≈ {den:.2e}. "
                "Compliance (first-stage effect of Z on D) is near zero; "
                "LATE is not identified."
            )
        theta = num / den
        phi = psi_a - theta * psi_b
        if w_full is None:
            influence = phi / den
            # Normalised by n, matching DoubleML, the weighted branch
            # below, and PLR / PLIV. This used ddof=1 until v1.21, which
            # inflated the LATE SE by sqrt(n/(n-1)) relative to all three.
            sigma2 = float(np.var(influence, ddof=0))
            se = float(np.sqrt(sigma2 / n))
        else:
            score = w * phi
            num_var = float(np.sum(score**2))
            den_var = abs(float(np.sum(w * psi_b)))
            se = float(np.sqrt(num_var)) / den_var if den_var > 0 else 0.0

        self._last_rep_oof = {
            "g0_hat": g0,
            "g1_hat": g1,
            "r0_hat": r0,
            "r1_hat": r1,
            "m_hat": m_hat,
            "m_hat_raw": m_hat_raw,
        }
        # Linear score elements in the DoubleML convention (theta = -sum
        # psi_b / sum psi_a), i.e. ours with the numerator/denominator
        # roles relabelled, for the base class's cluster recomputation.
        self._last_rep_score = {
            "psi_a": -psi_b,
            "psi_b": psi_a,
            "splits": splits,
            "weights": w_full,
        }

        n_clipped_lo = int(np.sum(m_hat_raw < lo))
        n_clipped_hi = int(np.sum(m_hat_raw > hi))
        self._last_rep_diagnostics = {
            "pscore_z_min": float(np.min(m_hat_raw)),
            "pscore_z_max": float(np.max(m_hat_raw)),
            "pscore_z_p01": float(np.quantile(m_hat_raw, 0.01)),
            "pscore_z_p99": float(np.quantile(m_hat_raw, 0.99)),
            "n_clipped_below": n_clipped_lo,
            "n_clipped_above": n_clipped_hi,
            "n_subgroup_fallback_g1": n_fallback_g1,
            "n_subgroup_fallback_g0": n_fallback_g0,
            "n_subgroup_fallback_r1": n_fallback_r1,
            "n_subgroup_fallback_r0": n_fallback_r0,
            "first_stage_E_psi_b": den,
            "weighted": w_full is not None,
        }
        return theta, se

    # ----- small helpers kept here (local to IIVM) -----

    # Subgroups below this size fall back to a constant (subgroup mean)
    # rather than fitting a flexible learner on pathologically small
    # data. Fitting a gradient-boosted forest on <10 rows almost always
    # overfits and poisons the influence function for the whole test
    # fold; falling back to the mean is biased but stable.
    _MIN_SUBGROUP_FIT = 10

    @staticmethod
    def _fit_predict_subgroup(
        learner: Any,
        X_sub: np.ndarray,
        y_sub: np.ndarray,
        X_te: np.ndarray,
        fallback_y: np.ndarray,
        weights_sub: Optional[np.ndarray] = None,
        arm_label: str = "(unspecified)",
    ) -> Tuple[np.ndarray, bool]:
        """Fit ``learner`` on a subgroup; fall back to subgroup mean if too small.

        Returns ``(predictions, fallback_used)`` where ``fallback_used``
        is True iff the subgroup mean replaced a flexible fit.
        """
        from statspai.exceptions import IdentificationFailure

        if len(X_sub) >= DoubleMLIIVM._MIN_SUBGROUP_FIT:
            clf = DoubleMLIIVM._fit_weighted(learner, X_sub, y_sub, weights_sub)
            return clf.predict(X_te), False
        if len(fallback_y) > 0:
            if weights_sub is not None and float(np.sum(weights_sub)) > 0:
                fallback_mean = float(np.average(fallback_y, weights=weights_sub))
            else:
                fallback_mean = float(np.mean(fallback_y))
            return (
                np.full(len(X_te), fallback_mean),
                True,
            )
        raise IdentificationFailure(  # pragma: no cover
            f"IIVM cross-fit produced an empty subgroup for {arm_label}; "
            "aborting rather than biasing the AIPW score with zeros.",
            recovery_hint=(
                "Reduce n_folds and rerun, or inspect the joint balance "
                "of (D, Z) in the data."
            ),
            diagnostics={"arm": arm_label, "subgroup_size": int(len(X_sub))},
            alternative_functions=[],
        )

    @staticmethod
    def _fit_predict_classifier(
        learner: Any,
        X_sub: np.ndarray,
        d_sub: np.ndarray,
        X_te: np.ndarray,
        weights_sub: Optional[np.ndarray] = None,
        arm_label: str = "(unspecified)",
    ) -> Tuple[np.ndarray, bool]:
        """Fit a classifier on (X_sub, d_sub); fall back to mean(d_sub).

        Returns ``(predictions, fallback_used)``.
        """
        from statspai.exceptions import IdentificationFailure

        if len(X_sub) >= DoubleMLIIVM._MIN_SUBGROUP_FIT and len(np.unique(d_sub)) > 1:
            clf = DoubleMLIIVM._fit_weighted(learner, X_sub, d_sub, weights_sub)
            return (
                proba_or_predict(clf, X_te, context="dml(model='iivm') ml_r"),
                False,
            )
        if len(d_sub) > 0:
            if weights_sub is not None and float(np.sum(weights_sub)) > 0:
                fallback_mean = float(np.average(d_sub, weights=weights_sub))
            else:
                fallback_mean = float(np.mean(d_sub))
            return np.full(len(X_te), fallback_mean), True
        raise IdentificationFailure(  # pragma: no cover
            f"IIVM cross-fit produced an empty subgroup for {arm_label}; "
            "aborting rather than biasing the first-stage score with zeros.",
            recovery_hint=(
                "Reduce n_folds and rerun, or inspect the joint balance "
                "of (D, Z) in the data."
            ),
            diagnostics={"arm": arm_label, "subgroup_size": int(len(X_sub))},
            alternative_functions=[],
        )
