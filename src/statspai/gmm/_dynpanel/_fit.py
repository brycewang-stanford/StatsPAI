"""Orchestration: specification -> design -> estimate -> inference -> tests.

This is the single place where a user-facing dynamic-panel call is turned
into numbers.  ``sp.xtabond`` is a thin presentation layer over
:func:`fit_dynamic_panel`.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from ...core._linalg import matrix_rank as _matrix_rank
from ...core._linalg import pinv as _pinv
from ...core._projection import origin_shift
from ...core.utils import refuse_label_columns
from ...exceptions import (
    AssumptionWarning,
    IdentificationFailure,
    MethodIncompatibility,
)
from ._data import PanelArrays, add_time_dummies, build_panel_arrays, unit_cluster_codes
from ._diagnostics import (
    check_instrument_count,
    difference_in_hansen,
    overid_test,
    serial_correlation_test,
)
from ._estimate import (
    gmm_solve,
    level_sigma2,
    moment_covariance,
    onestep_weight,
    psd_rank,
    safe_inv,
)
from ._inference import robust_sandwich, windmeijer_correction
from ._moments import build_design
from ._spec import (
    DynPanelSpec,
    GMMBlock,
    IVBlock,
    Term,
    normalize_lag_range,
    parse_terms,
    term_name,
)

__all__ = ["fit_dynamic_panel", "DynPanelFit"]

LagRange = Optional[Tuple[Optional[int], Optional[int]]]


class DynPanelFit(dict):
    """Plain result bag (a ``dict`` so it serialises without ceremony)."""


def fit_dynamic_panel(
    data,
    y: str,
    x: Optional[Sequence[str]] = None,
    id: str = "id",
    time: str = "time",
    lags: int = 1,
    gmm_lags: Tuple[int, Optional[int]] = (2, None),
    twostep: bool = False,
    robust: bool = True,
    predetermined: Optional[Sequence[str]] = None,
    endogenous: Optional[Sequence[str]] = None,
    predetermined_lags: LagRange = None,
    endogenous_lags: LagRange = None,
    collapse: bool = False,
    time_dummies: bool = False,
    method: str = "difference",
    transform: str = "fd",
    cluster: Optional[str] = None,
    steps: Optional[object] = None,
    iter_tol: float = 1e-10,
    iter_maxiter: int = 100,
    ah_instrument: str = "levels",
    constant: Optional[bool] = None,
    h: int = 3,
    iv_equation: Optional[str] = None,
    stacklevel: int = 3,
    time_dummy_rule: str = "xtdpd",
    iv_instruments: Optional[Sequence[str]] = None,
    instrumented: Optional[Sequence[str]] = None,
    sample: Optional[str] = None,
    iv_missing: str = "drop",
    singular_weight: str = "refuse",
    small: bool = False,
    artests: int = 2,
    sigma2_divisor: str = "n-k",
) -> DynPanelFit:
    """Fit Arellano-Bond difference GMM or Blundell-Bond system GMM.

    See ``sp.xtabond`` for the documented user-facing semantics; this
    function deliberately returns raw arrays and scalars so that the
    ``CausalResult`` packaging, the ``sp.panel`` dispatcher and the
    postestimation surface can each present them their own way.
    """
    if lags < 1:
        raise ValueError("lags must be >= 1 (a dynamic panel needs a lagged Y).")
    if h not in (1, 2, 3):
        raise ValueError(f"h must be 1, 2 or 3 (xtabond2's h()), got {h!r}.")
    if iv_equation not in (None, "diff", "level", "both"):
        raise ValueError(
            "iv_equation must be 'diff', 'level' or 'both', got " f"{iv_equation!r}."
        )
    if method not in ("difference", "system", "ah"):
        raise ValueError(
            f"method must be 'difference', 'system' or 'ah', got {method!r}."
        )
    if time_dummy_rule not in ("xtabond2", "xtdpd"):
        raise ValueError(
            "time_dummy_rule must be 'xtabond2' or 'xtdpd', got "
            f"{time_dummy_rule!r}."
        )
    if iv_missing not in ("drop", "zero"):
        raise ValueError(
            "sp.xtabond: iv_missing must be 'drop' (xtabond2's iv()) or 'zero' "
            f"(plm::pgmm), got {iv_missing!r}."
        )
    if singular_weight not in ("refuse", "invsym", "pinv"):
        raise ValueError(
            "sp.xtabond: singular_weight must be 'refuse', 'invsym' (xtabond2) "
            f"or 'pinv' (plm::pgmm), got {singular_weight!r}."
        )
    if sigma2_divisor not in ("n-k", "n"):
        raise MethodIncompatibility(
            "sp.xtabond: sigma2_divisor must be 'n-k' (Stata's xtabond) or 'n' "
            f"(xtabond2), got {sigma2_divisor!r}."
        )
    if isinstance(artests, bool) or int(artests) != artests or artests < 1:
        raise MethodIncompatibility(
            "sp.xtabond: artests must be a positive integer, the highest "
            f"order of the Arellano-Bond test, got {artests!r}."
        )
    artests = int(artests)
    ginv = "pinv" if singular_weight == "pinv" else "invsym"
    if ah_instrument not in ("levels", "differences"):
        raise ValueError(
            "ah_instrument must be 'levels' (instrument L2.y) or 'differences' "
            f"(instrument D.L2.y), got {ah_instrument!r}."
        )
    if cluster is not None and not robust:
        # One-step returned sigma2 * Minv (cluster ignored without a word);
        # two-step the uncorrected variance. xtabond2's help: cluster()
        # "implies robust", including the Windmeijer correction.
        raise MethodIncompatibility(
            f"cluster={cluster!r} asks for cluster-robust standard errors, "
            "and robust=False for classical ones; the two contradict each "
            "other (xtabond2: cluster() implies robust).",
            recovery_hint="Drop robust=False to cluster (Windmeijer-corrected "
            "for two-step), or drop cluster= for classical standard errors.",
            diagnostics={"cluster": cluster, "robust": False},
        )
    system = method == "system"
    anderson_hsiao = method == "ah"
    steps = _resolve_steps(steps, twostep)
    if constant is None:
        # The constant differences away, so it is only identified once the
        # level equation is stacked in; xtabond2 includes it by default there.
        constant = system
    # Difference GMM with a constant is Stata's default xtabond: the level
    # equation is stacked with one instrument, the constant itself. That is
    # one moment for one parameter, E[y - x'b - _cons] = 0, so the slopes are
    # those of the fit without it. Its weight has no cross block with the
    # differenced equation (Stata's xtdpd, xtabond2's h(2)).
    level_constant = bool(constant) and not system
    if level_constant and h == 3:
        h = 2

    x_terms = parse_terms(x)
    pre_terms = parse_terms(predetermined)
    endo_terms = parse_terms(endogenous)
    instr_terms = parse_terms(instrumented)
    extra_iv_terms = parse_terms(iv_instruments)

    exog_vars = list(dict.fromkeys(t.var for t in x_terms))
    pre_vars = list(dict.fromkeys(t.var for t in pre_terms))
    endo_vars = list(dict.fromkeys(t.var for t in endo_terms))
    instr_vars = list(dict.fromkeys(t.var for t in instr_terms))
    clash = set(instr_vars) & (set(exog_vars) | set(pre_vars) | set(endo_vars))
    if clash:
        raise ValueError(
            f"sp.xtabond: variable(s) {sorted(clash)} are listed in "
            "instrumented= and in another regressor class (x=, predetermined=, "
            "endogenous=); a variable belongs to exactly one class."
        )
    if instr_terms and not extra_iv_terms:
        raise ValueError(
            "sp.xtabond: instrumented= regressors get no instruments of their "
            "own; pass the standard instruments that identify them in "
            "iv_instruments= (for example iv_instruments=['L2.income'])."
        )
    overlap = (set(pre_vars) | set(endo_vars)) & set(exog_vars)
    if overlap:
        raise ValueError(
            f"variable(s) {sorted(overlap)} appear both as strictly exogenous "
            "and as predetermined/endogenous. A variable belongs to exactly "
            "one instrument class."
        )
    both = set(pre_vars) & set(endo_vars)
    if both:
        raise ValueError(
            f"variable(s) {sorted(both)} are declared both predetermined and "
            "endogenous; pick one."
        )

    iv_vars = list(dict.fromkeys(t.var for t in extra_iv_terms))
    needed = list(
        dict.fromkeys([y] + exog_vars + pre_vars + endo_vars + instr_vars + iv_vars)
    )
    refuse_label_columns(data, needed, function="sp.xtabond / sp.xtdpdsys")
    # ``cluster=id`` IS the default unit grouping, so it must not be pivoted
    # as a variable (the frame would carry the index column twice).
    cluster_is_unit = cluster is not None and cluster == id
    if cluster is not None and not cluster_is_unit and cluster not in needed:
        needed = needed + [cluster]
    if sample is not None and sample not in needed:
        needed = needed + [sample]
    panel = build_panel_arrays(
        data, id, time, needed, labels=[cluster] if cluster is not None else ()
    )

    row_mask = _sample_mask(panel, sample) if sample is not None else None
    origin: dict = {}
    if constant or not system:
        # with iv_missing='zero' an instrument that is not a regressor is set
        # to zero where it is missing, and that zero has to stay one
        fixed = [y, *pre_vars, *endo_vars, cluster, sample]
        if iv_missing == "zero" and system:
            fixed += iv_vars
        origin = _shift_far_exogenous(panel, exog_vars + instr_vars + iv_vars, fixed)
    _warn_if_levels_are_far(panel, [y, *pre_vars, *endo_vars], stacklevel)

    dummy_names: List[str] = []
    if time_dummies:
        dummy_names = add_time_dummies(panel, drop_first=1)

    horizon = panel.n_periods
    y_lag_min, y_lag_max = normalize_lag_range(gmm_lags, default_min=2, horizon=horizon)
    if y_lag_min < 2:
        raise ValueError(
            "gmm_lags minimum must be >= 2: only lags of at least 2 of the "
            "dependent variable are orthogonal to the first-differenced error."
        )
    pre_min, pre_max = normalize_lag_range(
        predetermined_lags, default_min=1, horizon=horizon
    )
    endo_min, endo_max = normalize_lag_range(
        endogenous_lags, default_min=2, horizon=horizon
    )

    def build(dummy_names: List[str], dummy_iv: Optional[List[str]] = None) -> Any:
        if dummy_iv is None:
            dummy_iv = dummy_names
        all_x_terms = (
            list(x_terms)
            + list(pre_terms)
            + list(endo_terms)
            + list(instr_terms)
            + [t for name in dummy_names for t in parse_terms([name])]
        )

        # One GMM block per instrumented variable for the transformed equation;
        # system GMM mirrors each with a level block whose instrument is the
        # lagged *difference* (Blundell-Bond).
        windows = (
            [(y, y_lag_min, y_lag_max)]
            + [(v, pre_min, pre_max) for v in pre_vars]
            + [(v, endo_min, endo_max) for v in endo_vars]
        )
        ah_extra_iv: List[Term] = []
        ah_blocks: List[GMMBlock] = []
        if anderson_hsiao:
            # Anderson-Hsiao uses ONE pooled instrument for the differenced lagged
            # dependent variable instead of Arellano-Bond's block-diagonal set:
            # y_{t-2} in levels, or its first difference. Both are expressible in
            # the same moment vocabulary -- the levels variant is a collapsed GMM
            # block with a single lag, the differences variant a standard IV
            # column -- so this is a different moment set, not a new estimator.
            if ah_instrument == "levels":
                ah_blocks = [
                    GMMBlock(y, y_lag_min, y_lag_min, collapse=True, equation="diff")
                ]
            else:
                ah_extra_iv.append(Term(y, y_lag_min))
            windows = windows[1:]  # the dependent variable is handled above

        gmm_blocks = ah_blocks + [
            GMMBlock(v, lo, hi, collapse=collapse, equation="diff")
            for v, lo, hi in windows
        ]
        if system:
            gmm_blocks += [
                GMMBlock(v, lo, hi, collapse=collapse, equation="level")
                for v, lo, hi in windows
            ]

        # xtabond2's iv() default is equation(both): one column carrying the
        # difference on transformed rows and the level on level rows.
        iv_eq = (
            iv_equation
            if (system and iv_equation is not None)
            else ("both" if system else "diff")
        )
        iv_terms = (
            list(ah_extra_iv)
            + list(x_terms)
            + list(extra_iv_terms)
            + [t for name in dummy_iv for t in parse_terms([name])]
        )
        iv_blocks = [IVBlock(t, equation=iv_eq) for t in iv_terms]

        spec = DynPanelSpec(
            y=y,
            y_lags=lags,
            x_terms=all_x_terms,
            gmm_blocks=gmm_blocks,
            iv_blocks=iv_blocks,
            transform=transform,
            level_equation=system or level_constant,
            constant=constant,
            row_mask=row_mask,
            iv_missing_zero=iv_missing == "zero",
        )
        design = build_design(panel, spec)
        design.spec = spec
        design.h = h
        if cluster is not None and not cluster_is_unit:
            design.set_clusters(unit_cluster_codes(panel, cluster))
        return design

    design = build(dummy_names)
    if dummy_names:
        # The dummies were made for every period of the panel. The lags and
        # the differencing remove the first periods from the transformed
        # equation, and a dummy for a period with no transformed row is not
        # identified by it. If the ones that are left cover every period
        # that has such a row, they sum to the constant there and one more
        # has to go. Stata's xtdpd checks this on the same rows, omits the
        # last dummy from the regressors and keeps it among the instruments;
        # so do we. In system GMM the level equation starts one period
        # earlier than the transformed one, and that period's dummy is
        # identified there: xtabond2 keeps it (the rule then runs over the
        # rows of both equations), xtdpd / xtdpdsys leave it out.
        period_of = {name: p + 1 for p, name in enumerate(dummy_names)}
        both_equations = system and time_dummy_rule == "xtabond2"
        rows_for_dummies = (
            np.ones(design.row_eq.shape, dtype=bool)
            if both_equations
            else design.row_eq == 0
        )
        present = set(np.unique(design.row_period[rows_for_dummies]).tolist())
        if both_equations and row_mask is not None:
            # A dummy's difference is also non-zero on the transformed rows
            # of the next period. Without sample= those periods always have
            # level rows too; with it the level equation can start later,
            # and xtabond2 ... if sample keeps that dummy (DemocracyIncome:
            # 82 instruments, L.democracy .6060511).
            on_diff = design.row_eq == 0
            present |= {
                int(p) - 1 for p in np.unique(design.row_period[on_diff]).tolist()
            }
        kept = [n for n in dummy_names if period_of[n] in present]
        dummy_iv = list(kept)
        if constant and system and len(kept) == len(present):
            kept = kept[:-1]
            if both_equations:
                # The level equation's constant instrument equals the sum
                # of the dummy instruments there (and their differences sum
                # to zero on the transformed rows), so one more instrument
                # is an exact copy. Dropping it leaves the instrument span,
                # and so the estimate, unchanged and keeps Z'HZ invertible.
                dummy_iv = dummy_iv[:-1]
        if len(kept) < len(dummy_names):
            design = build(kept, dummy_iv)
        while kept and _matrix_rank(design.W) < design.n_params:
            kept = kept[:-1]
            design = build(kept, dummy_iv)
        dummy_names = kept

    k = design.n_params
    m = design.n_instruments
    if m < k:
        raise IdentificationFailure(
            f"Under-identified: {m} instruments for {k} parameters. Widen "
            "gmm_lags, drop collapse=True, or add periods."
        )
    if design.n_rows < k + 1:
        raise ValueError(
            f"Not enough observations after differencing ({design.n_rows} rows "
            f"for {k} parameters)."
        )

    if steps != 1 and design.n_clusters <= m and singular_weight == "refuse":
        raise IdentificationFailure(
            f"Multi-step GMM with cluster={cluster!r} has {design.n_clusters} "
            f"clusters for {m} moment conditions. The efficient weight matrix "
            "is the inverse of a clustered moment covariance whose rank cannot "
            "exceed the number of clusters, so it is singular here and the "
            "estimate would be an artefact of whichever generalized inverse is "
            "used. Either keep the one-step estimator (its cluster-robust "
            "standard errors are valid at any cluster count), or reduce the "
            "moment count with collapse=True / a tighter gmm_lags window until "
            "it is below the cluster count. To reproduce xtabond2 or "
            "plm::pgmm anyway, pass singular_weight='invsym' or 'pinv'."
        )
    if steps != 1 and design.n_clusters <= m:
        warnings.warn(
            f"sp.xtabond: {m} moment conditions for {design.n_clusters} "
            f"clusters; the two-step weight is a generalized inverse "
            f"(singular_weight={singular_weight!r}) and the estimate depends on "
            "which one is used.",
            stacklevel=stacklevel,
        )

    gap_note = _warn_on_internal_gaps(panel, y, stacklevel=stacklevel + 1)
    instrument_note = check_instrument_count(
        m, design.n_units_used, stacklevel=stacklevel + 1
    )

    W, Z, dy = design.W, design.Z, design.dy
    # The sandwich meat and the AR-test variance are summed over clusters;
    # with no cluster= these are the units, which is the default convention.
    meat_rows = design.meat_rows
    meat_index = design.group_index()

    A1 = onestep_weight(design)
    beta1, Minv1, WZ = gmm_solve(W, Z, dy, A1)
    resid1 = dy - W @ beta1
    Omega1 = moment_covariance(Z, resid1, meat_rows, index=meat_index)
    V1_robust = robust_sandwich(Minv1, WZ, A1, Omega1)
    # ``small`` asks for the N - K divisor in the covariance whatever the
    # Sargan statistic uses, which is how xtabond2's small option behaves.
    sigma2_sargan = level_sigma2(resid1, design, 0 if sigma2_divisor == "n" else k)
    sigma2 = level_sigma2(resid1, design, k) if small else sigma2_sargan

    # The efficient (two-step) solve is computed even when the reported
    # estimate is one-step, because the heteroskedasticity-robust Hansen J is
    # defined at the two-step optimum. xtabond2 does the same, which is why it
    # prints both Sargan and Hansen for a one-step fit.
    #
    # When the user did *not* ask for two-step, a rank deficiency here is
    # about the Hansen J and nothing else, so the generic "two-step weight
    # matrix is singular" text would misattribute the problem. Catch it and
    # re-raise one warning that says what is actually unreliable.
    hansen_note: Optional[str] = None
    with warnings.catch_warnings(record=True) as aux:
        warnings.simplefilter("always")
        A2 = safe_inv(Omega1, "two-step weight matrix Z'êê'Z", ginv=ginv)
        beta2, Minv2, _ = gmm_solve(W, Z, dy, A2)
    resid2 = dy - W @ beta2
    if aux:
        if steps != 1:
            for record in aux:
                warnings.warn(record.message, stacklevel=stacklevel)
        else:
            hansen_note = (
                "The heteroskedasticity-robust Hansen J is evaluated at the "
                "two-step optimum, and that solve is rank-deficient here "
                f"({aux[0].message}). The reported Hansen statistic is "
                "unreliable; the one-step estimate and its standard errors "
                "are unaffected."
            )
            warnings.warn(hansen_note, stacklevel=stacklevel)

    n_steps_run = 1 if steps == 1 else 2
    converged: Optional[bool] = None
    if steps == "cue":
        beta, weight_final, Minv_final, converged, n_steps_run = _cue(
            W,
            Z,
            dy,
            meat_rows,
            beta2,
            iter_tol,
            iter_maxiter,
            stacklevel,
            index=meat_index,
        )
        resid = dy - W @ beta
        vcov = (
            robust_sandwich(
                Minv_final,
                WZ,
                weight_final,
                moment_covariance(Z, resid, meat_rows, index=meat_index),
            )
            if robust
            else Minv_final
        )
    elif steps == 1:
        beta, resid = beta1, resid1
        weight_final, Minv_final = A1, Minv1
        vcov = V1_robust if robust else sigma2 * Minv1
    else:
        if not robust:
            warnings.warn(
                "Multi-step GMM standard errors are downward biased in finite "
                "samples; robust=True (Windmeijer correction) is recommended.",
                stacklevel=stacklevel,
            )
        # Steps 3+ repeat the two-step recursion: re-estimate the moment
        # covariance at the current residuals, re-solve, repeat. `steps=2` is
        # the classic efficient two-step; 'iterated' runs it to a fixed point,
        # where beta and the weight it implies are mutually consistent.
        prev_resid, beta, resid = resid1, beta2, resid2
        weight_final, Minv_final = A2, Minv2
        shift = 0.0
        if steps != 2:
            limit = iter_maxiter if steps == "iterated" else int(steps)
            while n_steps_run < limit:
                Omega = moment_covariance(Z, resid, meat_rows, index=meat_index)
                A = safe_inv(Omega, f"step-{n_steps_run + 1} weight matrix", ginv=ginv)
                new_beta, Minv_new, _ = gmm_solve(W, Z, dy, A)
                shift = float(np.max(np.abs(new_beta - beta)))
                prev_resid = resid
                beta, Minv_final, weight_final = new_beta, Minv_new, A
                resid = dy - W @ beta
                n_steps_run += 1
                if steps == "iterated" and shift < iter_tol:
                    converged = True
                    break
            if steps == "iterated" and converged is None:
                converged = False
                warnings.warn(
                    f"Iterated GMM did not converge in {iter_maxiter} steps "
                    f"(last coefficient change {shift:.3g} > tol {iter_tol:g}). "
                    "The reported estimate is the last iterate, not a fixed "
                    "point; raise iter_maxiter or loosen iter_tol.",
                    stacklevel=stacklevel,
                )
        if robust:
            # Windmeijer (2005) is derived for the two-step estimator. For a
            # deeper recursion the same correction is applied with the
            # penultimate iterate playing the role of step 1 — exactly right
            # at steps=2 and its natural extension beyond.
            # When the weight is a generalized inverse, the moments it set
            # to zero are also left out of the one-step covariance that
            # enters the correction. Stata's xtdpd and xtabond2 get there by
            # inverting the weight back; with a weight of full rank the two
            # are the same matrix.
            # xtabond2 keeps the whole one-step covariance (checked on
            # DemocracyIncome25 and on a singular abdata fit), which is what
            # singular_weight='invsym' / 'pinv' ask for.
            V1_step = V1_robust
            kept = np.diag(weight_final) != 0
            if not kept.all() and singular_weight == "refuse":
                Omega_kept = np.zeros_like(weight_final)
                at = np.ix_(kept, kept)
                Omega_kept[at] = moment_covariance(
                    Z, prev_resid, meat_rows, index=meat_index
                )[at]
                V1_step = robust_sandwich(Minv1, WZ, A1, Omega_kept)
            vcov = windmeijer_correction(
                W,
                Z,
                WZ,
                prev_resid,
                resid,
                weight_final,
                Minv_final,
                V1_step,
                meat_rows,
                index=meat_index,
            )
        else:
            vcov = Minv_final

    var_diag = np.diag(vcov)
    if np.any(var_diag <= 0):
        warnings.warn(
            "Non-positive coefficient variance encountered — the model may be "
            "under-identified or the instrument set rank-deficient; the "
            "affected standard errors are unreliable.",
            stacklevel=stacklevel,
        )
    se = np.sqrt(np.maximum(var_diag, 0.0))

    ar_tests = _serial_correlation_tests(
        panel,
        design,
        beta,
        resid,
        vcov,
        weight_final,
        Minv_final,
        classical=(steps == 1 and not robust),
        sigma2=sigma2,
        orders=max(artests, 2),
    )
    df_small: Optional[int] = None
    if small:
        # xtabond2's small: the classical one-step covariance has the N - K
        # divisor already, the others get the usual cluster factor. The
        # specification tests above are left as they are.
        n_eq = design.n_rows_level if system else design.n_rows_diff
        if steps == 1 and not robust:
            df_small = n_eq - k
        else:
            g = design.n_clusters
            vcov = vcov * ((n_eq - 1) / (n_eq - k) * g / (g - 1))
            se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
            df_small = g - int(bool(constant))

    # Redundant instrument columns add no moment condition: the degrees of
    # freedom count the rank of Z, as Stata's xtabond and xtabond2 do by
    # dropping the collinear columns first.
    instrument_rank = psd_rank(Z.T @ Z)
    overid_df = instrument_rank - k
    sargan = overid_test(Z, resid1, A1, overid_df, scale=sigma2_sargan)
    hansen = overid_test(Z, resid2, A2, overid_df, scale=1.0)
    diff_hansen = difference_in_hansen(design, hansen["stat"], k, Omega1)

    if origin and constant:
        # _cons in the units of the regressors: c = c_shifted - origin'b
        by_name = {
            term_name(term): origin.get(term.var, 0.0) for term in x_terms + instr_terms
        }
        moved = np.array([by_name.get(n, 0.0) for n in design.regressor_names])
        at = design.regressor_names.index("_cons")
        back = np.eye(k)
        back[at] -= moved
        beta = back @ beta
        vcov = back @ vcov @ back.T
        se = se.copy()
        se[at] = np.sqrt(max(float(vcov[at, at]), 0.0))

    return DynPanelFit(
        beta=beta,
        se=se,
        vcov=vcov,
        names=design.regressor_names,
        n_obs=design.n_rows_level if system else design.n_rows_diff,
        n_obs_diff=design.n_rows_diff,
        n_obs_level=design.n_rows_level,
        n_obs_total=design.n_rows,
        n_units=design.n_units_used,
        n_clusters=design.n_clusters,
        cluster=cluster,
        steps=n_steps_run,
        steps_requested=steps,
        converged=converged,
        ah_instrument=ah_instrument if anderson_hsiao else None,
        method=method,
        constant=bool(constant),
        n_instruments=m,
        instrument_rank=instrument_rank,
        n_params=k,
        instrument_labels=design.instrument_labels,
        gmm_lags=(y_lag_min, None if y_lag_max >= horizon else y_lag_max),
        collapse=collapse,
        time_dummies=list(dummy_names),
        sigma2=sigma2,
        resid=resid,
        design=design,
        ar1=ar_tests[0],
        ar2=ar_tests[1],
        ar_tests=ar_tests,
        artests=artests,
        small=bool(small),
        df_small=df_small,
        sigma2_divisor=sigma2_divisor,
        sargan=sargan,
        hansen=hansen,
        difference_in_hansen=diff_hansen,
        gap_warning=gap_note,
        instrument_warning=instrument_note,
        hansen_warning=hansen_note,
    )


def _shift_far_exogenous(
    panel: PanelArrays,
    variables: Sequence[str],
    fixed: Sequence[Optional[str]],
) -> dict:
    """Measure the strictly exogenous variables that are far from zero (a
    timestamp) from their mean, in place, and return those means.

    Differencing removes the shift from the transformed equation. In the
    level equation a regressor moves by a multiple of the constant, and its
    instrument by a multiple of the constant's instrument, so the moment
    conditions span the same space. Without it ``Z'W`` has no digits left
    and system GMM returned a slope of zero. The lagged levels that
    instrument a predetermined or endogenous variable are not invariant to
    the origin, so those variables keep theirs.
    """
    origin = {}
    for v in dict.fromkeys(variables):
        if v in fixed:
            continue
        values = panel.get(v)
        seen = np.isfinite(values)
        shift = origin_shift(values[seen][:, None])
        if shift is not None:
            panel.values[v] = values - shift[0]
            origin[v] = float(shift[0])
    return origin


def _warn_if_levels_are_far(
    panel: PanelArrays, variables: Sequence[str], stacklevel: int
) -> None:
    """Warn when a variable whose lagged levels are instruments is far from
    zero: the estimates depend on its origin and lose their digits."""
    far = []
    for v in dict.fromkeys(variables):
        values = panel.get(v)
        if origin_shift(values[np.isfinite(values)][:, None]) is not None:
            far.append(v)
    if far:
        warnings.warn(
            f"sp.xtabond: the lagged levels of {far} are instruments, and the "
            "mean of these variables is more than 1,000 times their standard "
            "deviation. The moment conditions depend on where such a variable "
            "has its zero, and rounding leaves the estimates few correct "
            "digits. Measure it from a nearer origin (subtract a constant, "
            "for example its first value).",
            AssumptionWarning,
            stacklevel=stacklevel + 1,
        )


def _serial_correlation_tests(
    panel, design, beta, resid, vcov, weight, Minv, *, classical, sigma2, orders
):
    """AR(1) to AR(``orders``) tests on the first-differenced residuals.

    The test is always run in first differences (Roodman 2009, Sec. 3.5:
    deviations residuals are all mutually related), so after estimation in
    forward orthogonal deviations the residuals are recomputed on the
    first-differenced version of the same specification. Level-equation
    rows of system GMM do not enter. Returns one ``{'z', 'pvalue'}`` per
    order.
    """
    if design.transform == "fd":
        test, resid_test = design, resid
    else:
        test = build_design(panel, replace(design.spec, transform="fd"))
        resid_test = test.dy - test.W @ beta

    # The AR statistic sums over panel units even when the coefficient
    # covariance is clustered more coarsely (black box: xtabond2 with
    # cluster() matches this to 1e-12; the clustering enters through Avar).
    est_groups = design.unit_rows
    unit_group = {}
    for j, rows in enumerate(est_groups):
        for u in np.unique(design.row_unit[rows]).tolist():
            unit_group[u] = j
    n_groups = len(est_groups)
    test_units = test.row_unit
    for u in np.unique(test_units).tolist():
        if u not in unit_group:
            unit_group[u] = n_groups
            n_groups += 1
    groups_test = np.array([unit_group[u] for u in test_units.tolist()], dtype=np.int64)
    groups_est = np.array(
        [unit_group[u] for u in design.row_unit.tolist()], dtype=np.int64
    )

    blocks = (
        _classical_blocks(design, test, sigma2, panel.n_periods) if classical else None
    )

    common = dict(
        resid_test=resid_test,
        X_test=test.W,
        units_test=test.row_unit,
        periods_test=test.row_period,
        use_test=test.row_eq == 0,
        groups_test=groups_test,
        Z=design.Z,
        resid_est=resid,
        groups_est=groups_est,
        XZ=design.W.T @ design.Z,
        weight=weight,
        Minv=Minv,
        coef_vcov=vcov,
        n_groups=n_groups,
        classical_blocks=blocks,
    )
    return [serial_correlation_test(j, **common) for j in range(1, orders + 1)]


def _level_operator(design, rows, n_periods: int) -> np.ndarray:
    """Rows of the transform as weights on the unit's level errors.

    First differences: ``e_p - e_{p-1}``. Forward orthogonal deviations:
    the deviation operator on the balanced period grid (the one ``H`` is
    built from; black box: xtabond2's classical AR statistic after
    ``orthogonal`` matches this, to 1e-10, and not the unit-specific
    operator). Level-equation rows get zero rows: like xtabond2, the
    classical AR variance ignores their covariance with the differences.
    """
    out = np.zeros((rows.size, n_periods))
    operator = design.transform_operator
    for j, r in enumerate(rows):
        if design.row_eq[r] != 0:
            continue
        p = int(design.row_period[r])
        if operator is None:
            out[j, p] = 1.0
            if p >= 1:
                out[j, p - 1] = -1.0
        else:
            out[j] = operator[p - 1]
    return out


def _classical_blocks(design, test, sigma2: float, n_periods: int):
    """Per-unit error covariances for the classical AR variance.

    Under i.i.d. level errors with variance ``sigma2``, the covariance of
    two transformed errors is ``sigma2 * a'b`` for their level weights
    ``a``, ``b``. With ``h=1`` the one-step weight assumes ``H = I`` for the
    transformed errors, and the AR variance takes the same assumption:
    ``sigma2`` between a row and itself (same unit and period), zero
    otherwise (black box: xtabond2's ``h(1)`` statistics follow this
    structure).
    """
    blocks = []
    test_use = test.row_eq == 0
    test_rows_of = {}
    for rows in test.unit_rows:
        rows = rows[test_use[rows]]
        if rows.size:
            test_rows_of[int(test.row_unit[rows[0]])] = rows
    for est_rows in design.unit_rows:
        unit = int(design.row_unit[est_rows[0]])
        test_rows = test_rows_of.get(unit)
        if test_rows is None:
            continue
        if design.h == 1:
            same = (design.row_eq[est_rows] == 0)[:, None] & (
                design.row_period[est_rows][:, None]
                == test.row_period[test_rows][None, :]
            )
            c_et = sigma2 * same.astype(float)
            c_tt = sigma2 * np.eye(test_rows.size)
        else:
            a = _level_operator(design, est_rows, n_periods)
            b = _level_operator(test, test_rows, n_periods)
            c_et, c_tt = sigma2 * (a @ b.T), sigma2 * (b @ b.T)
        blocks.append((est_rows, test_rows, c_et, c_tt))
    return blocks


def _sample_mask(panel: "PanelArrays", sample: str) -> np.ndarray:
    """``(N, T)`` mask of the unit-periods ``sample=`` keeps.

    The indicator must be 0/1 (or boolean); a missing value, or a
    unit-period absent from the data, is outside the sample, as
    ``if sample == 1`` is in Stata.
    """
    arr = panel.get(sample)
    seen = arr[np.isfinite(arr)]
    bad = np.setdiff1d(np.unique(seen), [0.0, 1.0])
    if bad.size:
        raise ValueError(
            f"sp.xtabond: sample={sample!r} must be a 0/1 indicator; found "
            f"value(s) {bad[:5].tolist()}."
        )
    mask = np.asarray(arr == 1.0)
    if not mask.any():
        raise ValueError(
            f"sp.xtabond: sample={sample!r} selects no unit-period (no value 1)."
        )
    return mask


def _warn_on_internal_gaps(panel, y: str, stacklevel: int) -> Optional[str]:
    """Flag units missing an *interior* period of the dependent variable.

    This is an efficiency advisory, not a parity caveat. First differencing
    destroys two equations per hole (the difference *at* the missing period
    and the one *after* it); forward orthogonal deviations destroy one, so
    ``orthogonal=True`` is usually the better transform on a holed panel.

    Parity with Stata is exact here. An earlier version of this warning
    claimed the one-step weight matrix used a different gap convention and
    that coefficients differed from ``xtabond2`` by 2-6%. That was wrong,
    and the mistake is worth recording because it was a *reference* bug that
    read as an estimator bug: the fixture wrote the instrument set as
    ``gmm(L.n, lag(k k))``, and on a gapped panel that is not the same
    moment set as ``gmm(n, lag(k+1 k+1))``. Stata materialises the
    expression ``L.n`` row by row, so it is missing wherever the preceding
    row is absent, and ``xtabond2`` then lags that already-holed series —
    the instrument ends up needing both period ``t-k-1`` and period ``t-k``
    to exist. The two forms coincide on gap-free panels, which is why every
    other spec agreed.

    Against the level form, which is what ``gmm_lags`` actually names,
    StatsPAI matches ``xtabond2`` on holed panels to 1e-12 across
    one-step, two-step Windmeijer, FOD, system GMM and multi-regressor
    designs — see the ``I*`` specs in
    ``tests/reference_parity/_fixtures/_generate_dynpanel_stata.do``.

    Stata's own ``xtabond`` and ``xtdpdsys`` build their instruments from
    lagged expressions as well, so they change when ``tsfill`` adds the absent
    rows. After ``tsfill`` they agree with StatsPAI to 1e-14
    (``tests/reference_parity/test_dynpanel_gaps_stata.py``).
    """
    obs = panel.observed(y)
    idx = np.arange(panel.n_periods)
    has_gap = False
    for row in obs:
        present = idx[row]
        if present.size and (present[-1] - present[0] + 1) != present.size:
            has_gap = True
            break
    if not has_gap:
        return None
    msg = (
        "Panel has internal time gaps in the dependent variable. First "
        "differencing loses two equations per gap; consider orthogonal=True, "
        "since forward orthogonal deviations lose one. This is an efficiency "
        "note only — the estimator is unaffected otherwise. When cross-checking "
        "in Stata, run tsfill after xtset: xtabond, xtdpdsys and xtabond2 then "
        "give these numbers. Without it they lose the instruments whose row is "
        "absent although the value they refer to is observed. (xtabond2 also "
        "agrees without tsfill if the instruments are written on the level, "
        "gmm(y, lag(a b)), and not as gmm(L.y, ...).)"
    )
    warnings.warn(msg, stacklevel=stacklevel)
    return msg


def _resolve_steps(steps, twostep: bool):
    """Normalise ``steps`` / ``twostep`` to ``1``, an int, ``'iterated'`` or ``'cue'``.

    ``twostep`` predates ``steps`` and stays the documented switch for the
    common case; ``steps`` generalises it.  Passing both raises rather than
    resolving by a silent precedence rule — a caller writing
    ``twostep=True, steps=1`` has contradicted themselves.
    """
    if steps is None:
        return 2 if twostep else 1
    if twostep:
        raise ValueError(
            "pass either twostep= or steps=, not both: twostep=True is steps=2."
        )
    if isinstance(steps, str):
        if steps not in ("iterated", "cue"):
            raise ValueError(
                "steps must be a positive integer, 'iterated' or 'cue', got "
                f"{steps!r}."
            )
        return steps
    steps = int(steps)
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}.")
    return steps


def _cue(W, Z, dy, meat_rows, start, tol, maxiter, stacklevel, index=None):
    """Continuously-updated GMM (Hansen, Heaton & Yaron 1996).

    Minimises ``g(β)' Ω(β)^{-1} g(β)`` with the weight re-evaluated at every
    trial ``β`` rather than held at a first-step estimate.  That removes the
    two-step estimator's dependence on preliminary residuals — the very
    dependence the Windmeijer correction exists to patch — at the cost of a
    non-quadratic, generally non-convex objective, so this is a numerical
    optimisation rather than a solve.

    The two-step estimate is used only as a starting point; the objective
    itself is invariant to the starting weight, which is the property worth
    testing against.

    References
    ----------
    Hansen, L.P., Heaton, J. and Yaron, A. (1996). Finite-sample properties
    of some alternative GMM estimators. *Journal of Business & Economic
    Statistics* 14(3), 262-280. [@hansen1996finite]
    """
    from scipy.optimize import minimize

    def objective(beta: np.ndarray) -> float:
        resid = dy - W @ beta
        Omega = moment_covariance(Z, resid, meat_rows, index=index)
        g = Z.T @ resid
        try:
            weight = np.linalg.inv(Omega)
        except np.linalg.LinAlgError:
            weight = _pinv(Omega)
        return float(g @ weight @ g)

    result = minimize(
        objective,
        np.asarray(start, dtype=float),
        method="Nelder-Mead",
        options={"xatol": tol, "fatol": tol, "maxiter": maxiter * 200},
    )
    beta = np.asarray(result.x, dtype=float)
    if not result.success:
        warnings.warn(
            "Continuously-updated GMM did not converge "
            f"({result.message}). The reported estimate is the last iterate; "
            "the CUE objective is non-convex, so a different starting point "
            "or a larger iter_maxiter may help.",
            stacklevel=stacklevel,
        )
    resid = dy - W @ beta
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        weight = safe_inv(
            moment_covariance(Z, resid, meat_rows, index=index), "CUE weight"
        )
    WZ = W.T @ Z
    Minv = safe_inv(WZ @ weight @ WZ.T, "CUE moment matrix")
    return beta, weight, Minv, bool(result.success), int(result.nit)
