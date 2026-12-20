"""Opt-in joint inference upgrades for the BJS imputation estimator.

Under its default leads (``pretrend_method='bjs'``) ``did_imputation()``
already reports an analytic joint Wald test with the full
cluster-robust covariance.  Under the other two lead conventions it
sums the squared z statistics, which ignores the covariance between
leads that share unit-effect estimates.

This module adds :func:`bjs_pretrend_joint`, which takes the covariance
of the leads from a cluster bootstrap of the whole estimator, whatever
the convention.

References
----------
Borusyak, K., Jaravel, X. and Spiess, J. (2024).
    "Revisiting Event-Study Designs: Robust and Efficient Estimation."
    *Review of Economic Studies*, 91(6), 3253-3285.
    Appendix discussion of joint pre-trend testing. [@borusyak2024revisiting]
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._input_validation import check_columns
from ..core._call_record import records_call
from ..core._vcov_spec import accepts_vce
from ..core.results import CausalResult
from ..exceptions import ColumnNotFound, MethodIncompatibility
from ._core import joint_wald
from .did_imputation import did_imputation


@records_call("bjs_pretrend_joint")
@accepts_aliases(covariates="controls", cohort="first_treat", g="first_treat")
@accepts_vce(default=None)
def bjs_pretrend_joint(
    result: CausalResult,
    data: pd.DataFrame,
    y: str,
    group: str,
    time: str,
    first_treat: str,
    controls: Optional[List[str]] = None,
    cluster: Optional[str] = None,
    horizon: Optional[List[int]] = None,
    n_boot: int = 300,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Cluster-bootstrap joint Wald test for BJS pre-treatment coefficients.

    Parameters
    ----------
    result : CausalResult
        Output of :func:`did_imputation` on ``data`` with a non-trivial
        ``horizon`` that covers negative values.  Only its
        ``model_info['event_study']`` frame is consulted, to look up
        the observed pre-period point estimates that we re-test with
        a covariance-aware statistic.
    data, y, group, time, first_treat, controls, cluster :
        Same arguments you passed to the original
        :func:`did_imputation` call.  Needed to re-run BJS on each
        cluster-bootstrap resample.
    horizon : list of int, optional
        If omitted, inferred from ``result.model_info['event_study']``.
    n_boot : int, default 300
        Cluster-bootstrap replications.  Clusters are sampled with
        replacement; unit ids are reassigned in the resampled frame
        so BJS refits cleanly.
    seed : int, optional
        RNG seed for reproducibility.

    Returns
    -------
    dict
        ``{'statistic', 'df', 'pvalue', 'method', 'n_boot',
           'pre_cov'}`` where ``pre_cov`` is the bootstrap covariance
        matrix used for the Wald quadratic form.

    Notes
    -----
    The refits use the lead convention (``pretrend_method``), the weights
    and the ``shift`` recorded on ``result``. Before resampling, the
    estimator is refitted once on ``data``; if that does not return the
    leads of ``result`` (another sample, other controls, ``fe=`` or
    covariate interactions that this function cannot repeat), a
    ``MethodIncompatibility`` is raised, because the bootstrap covariance
    would belong to a different estimator.

    .. versionchanged:: 1.61.0
        The refits follow ``result``'s ``pretrend_method``, ``weights`` and
        ``shift``; they always used the default leads before. The statistic
        no longer depends on the unit of the outcome (a fixed 1e-10 was
        added to every variance).

    Cost:  ``n_boot`` full BJS re-fits.  On a 10 000-row balanced
    panel with |horizon|=10, expect roughly
    ``n_boot × 0.3 s = 90 s`` for the default ``n_boot=300`` — the
    function is therefore opt-in, not run by default inside
    :func:`did_imputation`.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.dgp_did(n_units=120, n_periods=8, staggered=True,
    ...                 seed=0)
    >>> df['first_treat'] = df['first_treat'].fillna(0).astype(int)
    >>> imp = sp.did_imputation(
    ...     df, y='y', group='unit', time='time',
    ...     first_treat='first_treat', horizon=[-3, -2, -1, 0, 1, 2])
    >>> jt = sp.bjs_pretrend_joint(
    ...     imp, df, y='y', group='unit', time='time',
    ...     first_treat='first_treat', n_boot=50, seed=0)
    >>> jt['df']
    3
    >>> jt['method']
    'cluster-bootstrap'
    """
    es = result.model_info.get("event_study") if result.model_info else None
    if es is None or len(es) == 0:
        raise ValueError(
            "result is missing an event-study table.  Re-run "
            "did_imputation() with a non-empty `horizon=` argument."
        )

    method = str(getattr(result, "method", ""))
    if "imputation" not in method.lower():
        # The statistic re-tests the leads of THIS fit with a covariance
        # bootstrapped from did_imputation re-fits; pairing another
        # estimator's leads with that covariance is a different, unjustified
        # test, even though the event-study table has the same columns.
        raise MethodIncompatibility(
            "bjs_pretrend_joint re-tests the leads of a did_imputation fit; "
            f"this result comes from {method or 'an unknown estimator'!r}.",
            recovery_hint=(
                "Fit sp.did_imputation(data, y=, group=<unit id>, time=, "
                "first_treat=, horizon=[-3, ..., 3]) and pass that result "
                "with the same arguments."
            ),
            alternative_functions=["sp.did_imputation", "sp.pretrends_summary"],
        )
    check_columns(
        data,
        {"y": y, "group": group, "time": time, "first_treat": first_treat},
        function="sp.bjs_pretrend_joint",
        extra_hint="Pass the same data and columns as did_imputation.",
    )
    if group == first_treat or data.duplicated([group, time]).any():
        raise MethodIncompatibility(
            f"bjs_pretrend_joint: group={group!r} does not identify units "
            f"(rows repeat within ({group!r}, {time!r})). `group` is the unit "
            "id; the cohort column goes in `first_treat`.",
            recovery_hint=(
                "Pass the unit identifier as group=, exactly as in the "
                "did_imputation call."
            ),
        )

    if horizon is None:
        horizon = sorted(es["relative_time"].astype(int).tolist())

    pre_rows = es[es["relative_time"] < 0].sort_values("relative_time")
    if len(pre_rows) == 0:
        raise ValueError(
            "No pre-treatment horizons found in the event study — "
            "cannot run a pre-trend test."
        )
    pre_k = pre_rows["relative_time"].astype(int).to_numpy()
    pre_att = pre_rows["att"].astype(float).to_numpy()
    K = len(pre_k)

    cluster_col = cluster if cluster is not None else group
    if cluster_col not in data.columns:
        raise ColumnNotFound.from_missing(
            {"cluster": cluster_col},
            list(data.columns),
            message=f"Cluster column '{cluster_col}' not found in data.",
        )

    info = result.model_info
    refit_kw: Dict[str, Any] = dict(
        y=y,
        group=group,
        time=time,
        first_treat=first_treat,
        controls=controls,
        horizon=horizon,
        cluster=cluster_col,
        weights=info.get("weights"),
        shift=int(info.get("shift") or 0),
        pretrend_method=info.get("pretrend_method", "bjs"),
    )

    def leads(frame: pd.DataFrame) -> Optional[np.ndarray]:
        es_b = did_imputation(frame, **refit_kw).model_info.get("event_study")
        if es_b is None or len(es_b) == 0:
            return None
        sub = es_b[es_b["relative_time"].isin(pre_k)].sort_values("relative_time")
        return sub["att"].to_numpy(dtype=float) if len(sub) == K else None

    with warnings.catch_warnings():
        # repeats of what the original call already reported
        warnings.simplefilter("ignore")
        try:
            again = leads(data)
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            # the resamples fail for the same reason, reported below
            again = pre_att
    scale = float(np.max(np.abs(pre_rows["se"].to_numpy(dtype=float))))
    if again is None or not np.allclose(again, pre_att, rtol=1e-6, atol=1e-6 * scale):
        raise MethodIncompatibility(
            "bjs_pretrend_joint: refitting did_imputation on `data` with these "
            "arguments does not return the leads of `result`, so the bootstrap "
            "covariance would belong to another estimator.",
            recovery_hint=(
                "Pass the data, controls and horizon of the original call. For a "
                "fit with fe=, unit_covariates= or time_covariates=, read the "
                "analytic joint test in result.model_info['pretrend_test']."
            ),
            diagnostics={
                "leads_result": pre_att.tolist(),
                "leads_refit": None if again is None else again.tolist(),
            },
        )

    clusters = pd.Index(data[cluster_col].unique())
    G = len(clusters)
    rng = np.random.default_rng(seed)

    boot_mat = np.full((n_boot, K), np.nan)
    # Remember the most recent unexpected error so that if many / all
    # bootstrap replications fail we can surface it to the user rather
    # than silently claim "not enough reps succeeded".
    last_unexpected: Optional[Exception] = None
    last_expected: Optional[Exception] = None
    for b in range(n_boot):
        picks = rng.choice(clusters, size=G, replace=True)
        frames = []
        for j, c in enumerate(picks):
            chunk = data[data[cluster_col] == c].copy()
            # Relabel unit ids so the FE refit sees distinct units.
            chunk[group] = chunk[group].astype(str) + f"_b{j}"
            frames.append(chunk)
        bdf = pd.concat(frames, ignore_index=True)
        try:
            est_b = leads(bdf)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            # Expected failures on pathological resamples (e.g. a draw
            # that happens to drop all eventually-treated units).  Skip,
            # but keep the reason: when every draw fails it is the reason.
            last_expected = exc
            continue
        except Exception as exc:
            # Anything else is likely a genuine bug in BJS — keep the
            # last one around so we can report it below if the run fails.
            last_unexpected = exc
            continue

        if est_b is not None:
            boot_mat[b] = est_b

    valid = ~np.any(np.isnan(boot_mat), axis=1)
    if valid.sum() < K + 1:
        extra = "".join(
            f"  {label}: {type(err).__name__}: {err}"
            for label, err in (
                ("Last unexpected error", last_unexpected),
                ("Last refit error", last_expected),
            )
            if err is not None
        )
        raise RuntimeError(
            f"Only {int(valid.sum())} / {n_boot} bootstrap replications "
            f"succeeded — not enough to estimate the {K}×{K} covariance." + extra
        )
    boot_valid = boot_mat[valid]
    # Centre around the bootstrap mean so the cov estimator is unbiased
    # for Var(τ̂) under the empirical bootstrap distribution.
    cov = np.cov(boot_valid, rowvar=False, ddof=1)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]])
    out = joint_wald(pre_att, cov)

    return {
        "statistic": out["statistic"],
        "df": out["df"],
        "pvalue": out["pvalue"],
        "method": "cluster-bootstrap",
        "n_boot": int(valid.sum()),
        "pre_cov": cov,
    }
