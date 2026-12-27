"""
``sp.design_robust_event_study``: a two-way fixed-effects event study.

The function regresses the outcome on one dummy per relative time in
``[-leads, lags]`` except -1, one unreported dummy for treated rows later
than ``lags``, and unit and period effects. Standard errors are clustered.
The headline is the mean of the post-treatment coefficients. R
``fixest::feols`` with the same dummies gives the same coefficients
(``tests/reference_parity/test_design_robust_es_parity.py``).

Nothing here makes the regression robust to treatment effects that differ
across cohorts. What it does report is where such effects would go: the
weights that every coefficient puts on the effect of every cohort at every
relative time (Sun and Abraham 2021), equal to Stata ``eventstudyweights``
(``tests/reference_parity/test_design_robust_weights_parity.py``). Wright
(2026, arXiv 2601.18801) [@design_robust_es2026] develops further
diagnostics, sensitivity analysis and orthogonal scores for this
regression. None of them is implemented here.
"""

from __future__ import annotations

import warnings
from typing import List, Literal, Optional

import numpy as np
import pandas as pd

from ..core._call_record import records_call
from ..core._vcov_spec import accepts_vce
from ..core.results import CausalResult
from . import _crit
from ._core import calendar_time_aware as _calendar_time_aware
from ._core import fe_dof_not_nested, never_treated_coded, scaled_pinv


def _implicit_weights(
    X: np.ndarray,
    bread: np.ndarray,
    cohort: np.ndarray,
    rel_time: np.ndarray,
    rel_times: List[int],
) -> pd.DataFrame:
    """Weights of the event-study coefficients on the cohort effects.

    ``X`` holds the dummies after projecting out the fixed effects and
    ``bread`` the rows of ``(X'X)^-1`` of the reported ones. The auxiliary
    regression of Sun and Abraham (2021) has a cell indicator ``I`` as its
    outcome; by Frisch-Waugh its coefficients are ``(X'X)^-1 X'I``, and
    ``X'I`` is the sum of the rows of ``X`` in the cell.
    """
    ever = np.isfinite(rel_time)
    cells = pd.DataFrame({"cohort": cohort[ever], "rel_time": rel_time[ever]})
    sums = pd.DataFrame(X[ever]).groupby(
        [cells["cohort"], cells["rel_time"]], sort=True
    )
    total = sums.sum()
    w = total.to_numpy() @ bread.T  # cells x reported coefficients
    index = total.index.to_frame(index=False)
    blocks = [
        index.assign(coefficient=k, weight=w[:, j]) for j, k in enumerate(rel_times)
    ]
    out = pd.concat(blocks, ignore_index=True)
    out["rel_time"] = out["rel_time"].astype(int)
    return out[["coefficient", "cohort", "rel_time", "weight"]]


@records_call("design_robust_event_study")
@accepts_vce(default=None)
@_calendar_time_aware(time="time", cohort="treat", numeric_gaps=True)
def design_robust_event_study(
    data: pd.DataFrame,
    y: str,
    treat: str,
    time: str,
    id: str,
    leads: int = 4,
    lags: int = 4,
    cluster: Optional[str] = None,
    alpha: float = 0.05,
    parity: Optional[Literal["r", "stata"]] = None,
    crit_dist: Optional[Literal["t", "normal"]] = None,
) -> CausalResult:
    """
    Two-way fixed-effects event study with clustered standard errors.

    Despite the name, this is the ordinary dummy-variable event study. It is
    not robust to treatment effects that differ across cohorts and it
    applies no orthogonalisation. With staggered adoption and heterogeneous
    effects each coefficient can mix in effects from other relative times
    (Sun and Abraham 2021). ``model_info['weights']`` shows by how much.
    Use :func:`statspai.sun_abraham`, :func:`statspai.callaway_santanna` or
    :func:`statspai.did_imputation` for estimates that do not mix them.

    Parameters
    ----------
    data : pd.DataFrame
    y, treat, time, id : str
        Same conventions as :func:`callaway_santanna`.
    leads, lags : int
        Event-time window. Treated observations later than ``lags`` are
        absorbed by an unreported dummy, so they are neither reported nor
        used as comparisons; their count and pooled coefficient are in
        ``model_info['diagnostics']``. Observations earlier than
        ``-leads`` stay in the reference category with ``-1``.
    cluster : str, optional
    alpha : float
    parity : {'r', 'stata'}, optional
        Report the standard errors, p-values and limits of
        ``fixest::feols(cluster =)`` (``'r'``) or Stata ``reghdfe,
        vce(cluster)`` (``'stata'``), which agree. The covariance is
        multiplied by ``G / (G - 1) * (N - 1) / (N - K)``, where ``K``
        counts the dummies and every fixed effect not nested in the
        clusters, and the reference distribution is t with ``G - 1``
        degrees of freedom. By default ``K`` leaves out the fixed effects
        and ``N`` replaces ``N - 1``, which gives smaller standard errors.
    crit_dist : {'t', 'normal'}, optional
        Reference distribution of the p-values and limits; estimates and
        standard errors do not change. ``'t'`` (the default since 1.62) is
        what ``fixest::feols`` and Stata ``reghdfe`` use: t with
        ``G - 1`` degrees of freedom, ``G`` the number of clusters.
        ``'normal'`` keeps the rule of 1.61 and earlier.

    Returns
    -------
    CausalResult
        The estimate is the mean of the coefficients at relative time 0 to
        ``lags``, with the standard error from their clustered covariance.
        ``model_info['event_study']`` holds the coefficients.

    Notes
    -----
    ``model_info['weights']`` is a table with one row per (reported
    coefficient ``coefficient``, ``cohort``, ``rel_time``) and the column
    ``weight``: the coefficient on that event-time dummy when the indicator
    of the (cohort, relative time) cell replaces the outcome. Under parallel
    trends the coefficient estimates the sum of ``weight`` times the
    effect of the cell. For coefficient ``k`` the weights sum to 1 over the
    cells at relative time ``k``, to 0 over every other relative time with
    its own dummy, and to -1 over the omitted relative times. The weights do
    not depend on the outcome.

    ``model_info['diagnostics']`` summarises them:

    * ``n_negative_weight_periods``: the number of reported relative times
      whose coefficient puts a negative weight on some cohort's effect at
      that same relative time.
    * ``max_contamination``: the largest over the reported coefficients of
      the sum of absolute weights on post-treatment cells at **other**
      relative times.
    * ``contamination_warning``: whether that number is above 1e-8, so that
      effects that differ across cohorts would leak into some coefficient.
      It says nothing about whether the effects do differ: the weights
      depend on the design only.

    .. versionchanged:: 1.61.0
        ``weights`` was a copy of the coefficients,
        ``n_negative_weight_periods`` counted negative coefficients and
        ``contamination_warning`` compared that count with ``leads``.
        Estimates and standard errors are unchanged.

    References
    ----------
    Related work, not implemented here: Wright, C. S. (2026),
    arXiv 2601.18801. [@design_robust_es2026]

    Sun and Abraham (2021). [@sun2021estimating]

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.dgp_did(n_units=120, n_periods=8, staggered=True,
    ...                 seed=0)
    >>> df['first_treat'] = df['first_treat'].fillna(0).astype(int)
    >>> res = sp.design_robust_event_study(
    ...     df, y='y', treat='first_treat', time='time', id='unit',
    ...     leads=2, lags=2)
    >>> round(float(res.estimate), 4)  # the DGP's effect is 0.5
    0.4055
    >>> diag = res.model_info['diagnostics']
    >>> diag['n_negative_weight_periods'], diag['contamination_warning']
    (0, True)
    >>> diag['n_obs_binned_post']  # treated rows later than ``lags``
    61
    """
    parity = _crit.check_parity(parity, "design_robust_event_study")
    crit_rule = _crit.resolve_crit_dist(
        _crit.check_crit_dist(
            crit_dist,
            parity,
            function="design_robust_event_study",
            legacy="normal",
            since="1.62",
        )
    )
    # ``cluster`` may name the unit column itself: selecting it twice would
    # make ``df[id]`` a two-column frame (AttributeError before 2026-12-20).
    keep_cols = list(
        dict.fromkeys([y, treat, time, id] + ([cluster] if cluster else []))
    )
    df = never_treated_coded(data, treat)[keep_cols].dropna().reset_index(drop=True)
    cluster_col = cluster or id

    # Build event time
    treat_arr = df[treat].to_numpy()
    df["_rel_time"] = np.where(treat_arr > 0, df[time] - treat_arr, np.nan).astype(
        float
    )
    df["_treated"] = (treat_arr > 0).astype(int)

    # Build TWFE event-study dummies for k in [-leads, lags]
    rel_times = list(range(-leads, lags + 1))
    rel_times = [k for k in rel_times if k != -1]  # omit -1 as base
    for k in rel_times:
        df[f"_es_{k}"] = ((df["_rel_time"] == k)).astype(int)

    # Treated observations later than the last reported lag get their own
    # (unreported) dummy. Without it they sit in the omitted category next
    # to the never-treated and not-yet-treated rows, so already-treated
    # outcomes serve as the comparison for every reported coefficient.
    #
    # correctness fix (2026-10): the bin was missing. With a homogeneous
    # effect of 2.0 and exposure running to four periods, ``lags=2``
    # returned 1.21 and a spurious pre-trend of -0.45.
    nuis_cols = []
    post_bin = (df["_rel_time"] > lags).astype(int)
    n_binned_post = int(post_bin.sum())
    if n_binned_post > 0:
        df["_es_post_bin"] = post_bin
        nuis_cols.append("_es_post_bin")

    # OLS with id and time fixed effects, demeaned.  The within-transform
    # below uses ``id`` / ``time`` groupers directly, so we only keep
    # the category-code columns for potential downstream reporting.
    df_demean = df.copy()
    df_demean["_id_fe"] = df[id].astype("category").cat.codes
    df_demean["_t_fe"] = df[time].astype("category").cat.codes
    # Within transform via mean-removal (id then time, alternating, 5 iters)
    report_cols = [f"_es_{k}" for k in rel_times]
    es_cols = report_cols + nuis_cols
    n_report = len(report_cols)
    work = df_demean[[y] + es_cols].copy()
    work[id] = df_demean[id].values
    work[time] = df_demean[time].values
    from .event_study import _one_sweep_is_exact

    if _one_sweep_is_exact(work[id].to_numpy(), work[time].to_numpy(), None):
        # Balanced panel: alternating unit / period means reach the two-way
        # projection in the first sweep (the historical path, kept so that
        # balanced-panel results do not move in the last bit).
        for _ in range(5):
            for grouper in [id, time]:
                mu = work.groupby(grouper)[[y] + es_cols].transform("mean")
                work[[y] + es_cols] = work[[y] + es_cols] - mu
    else:
        # ⚠️ correctness fix (2026-12-20): five alternating sweeps are not
        # the two-way projection on an unbalanced panel. Against
        # fixest::feols on tests/reference_parity/_fixtures/
        # design_robust_es_data.csv the coefficients were off by 1.3e-3
        # when each unit is observed in six of ten periods, and by more
        # than the effect itself with three of ten. The exact projection
        # is the one sp.sun_abraham and sp.event_study use.
        from ._sa_within import TwoWayFE

        u_codes, u_lev = pd.factorize(work[id].to_numpy())
        t_codes, t_lev = pd.factorize(work[time].to_numpy())
        proj = TwoWayFE(
            u_codes.astype(np.int64),
            t_codes.astype(np.int64),
            len(u_lev),
            len(t_lev),
            np.ones(len(work)),
        )
        work[[y] + es_cols] = proj.demean(work[[y] + es_cols].to_numpy(float))

    Y = work[y].to_numpy(float)
    X = work[es_cols].to_numpy(float)
    n = len(Y)
    try:
        XtX_inv = scaled_pinv(X, X)
        beta = XtX_inv @ X.T @ Y
        resid = Y - X @ beta
        # Cluster-robust SE on cluster_col
        clusters = df_demean[cluster_col].to_numpy()
        unique_clusters = np.unique(clusters)
        meat = np.zeros((X.shape[1], X.shape[1]))
        for c in unique_clusters:
            mask = clusters == c
            Xc = X[mask]
            ec = resid[mask]
            score = Xc.T @ ec
            meat += np.outer(score, score)
        n_c = len(unique_clusters)
        adj = (n_c / max(n_c - 1, 1)) * (n / max(n - X.shape[1], 1))
        if parity is not None:
            k_all = X.shape[1] + fe_dof_not_nested(df, [id, time], cluster_col)
            adj = (n_c / max(n_c - 1, 1)) * ((n - 1) / max(n - k_all, 1))
        vcov = adj * XtX_inv @ meat @ XtX_inv
        se_beta = np.sqrt(np.maximum(np.diag(vcov), 0.0))
    except np.linalg.LinAlgError:
        beta = np.zeros(len(es_cols))
        se_beta = np.full(len(es_cols), np.nan)
        vcov = np.full((len(es_cols), len(es_cols)), np.nan)

    # Keep the nuisance bin out of everything that is reported.
    binned_post_coef = float(beta[n_report]) if nuis_cols else None
    beta = beta[:n_report]
    se_beta = se_beta[:n_report]
    vcov = vcov[:n_report, :n_report]

    weights = _implicit_weights(
        X,
        XtX_inv[:n_report],
        df[treat].to_numpy(),
        df["_rel_time"].to_numpy(dtype=float),
        rel_times,
    )

    ref_dist, crit_df = _crit.crit_spec(
        parity,
        clustered=True,
        n_clusters=df[cluster_col].nunique(),
        df_resid=None,
        crit_dist=crit_rule,
    )
    crit = _crit.crit_value(alpha, ref_dist, crit_df)
    es_df = pd.DataFrame(
        {
            "rel_time": rel_times,
            "att": beta,
            "se": se_beta,
            "ci_low": beta - crit * se_beta,
            "ci_high": beta + crit * se_beta,
        }
    )

    # Headline: avg post-treatment effect.
    # ⚠️ correctness fix (2026-07): the SE of the post-period average is
    # sqrt(w' V w) with w = 1/m, using the full cluster-robust ``vcov``
    # computed above.  The historical formula sqrt(sum se_k^2)/m assumed
    # independent event-time coefficients (they share a reference period
    # and fixed effects, so off-diagonals are large), and a failed vcov
    # was papered over with a fabricated 1e-6 SE instead of NaN.
    head_js = [j for j, k in enumerate(rel_times) if k >= 0]
    if not head_js:  # no post period estimable: average all coefficients
        head_js = list(range(len(rel_times)))
    m_head = len(head_js)
    att_avg = float(np.mean(beta[head_js]))
    w_head = np.full(m_head, 1.0 / m_head)
    v_head = vcov[np.ix_(head_js, head_js)]
    var_head = float(w_head @ v_head @ w_head)
    if np.isfinite(var_head) and var_head > 0:
        se_avg = float(np.sqrt(var_head))
    else:
        warnings.warn(
            "design_robust_event_study: cluster-robust vcov of the headline "
            "average is unavailable (singular design or degenerate variance); "
            "reporting SE as NaN.",
            UserWarning,
            stacklevel=2,
        )
        se_avg = float("nan")

    own = weights["rel_time"] == weights["coefficient"]
    n_negative = int(
        weights.loc[own & (weights["weight"] < -1e-10), "coefficient"].nunique()
    )
    leaked = weights.loc[~own & (weights["rel_time"] >= 0)]
    by_coef = leaked["weight"].abs().groupby(leaked["coefficient"]).sum()
    max_contamination = float(by_coef.max()) if len(by_coef) else 0.0
    diagnostics = {
        "n_negative_weight_periods": n_negative,
        "max_contamination": max_contamination,
        "contamination_warning": max_contamination > 1e-8,
        "n_obs_binned_post": n_binned_post,
        "binned_post_coef": binned_post_coef,
    }

    ci = (att_avg - crit * se_avg, att_avg + crit * se_avg)
    z = att_avg / se_avg if se_avg > 0 else 0.0
    pvalue = _crit.two_sided_p(z, ref_dist, crit_df)

    _result = CausalResult(
        method="Event-Study (TWFE, relative-time dummies)",
        estimand="ATT (avg post)",
        estimate=att_avg,
        se=se_avg,
        pvalue=pvalue,
        ci=ci,
        alpha=alpha,
        n_obs=n,
        model_info={
            "estimator": "design_robust_event_study",
            "event_study": es_df,
            "weights": weights,
            "diagnostics": diagnostics,
            "conventions": _crit.conventions(parity, ref_dist, crit_df),
            "reference": (
                "Related work, not implemented: Wright (2026), arXiv 2601.18801"
            ),
        },
        _citation_key="design_robust_es",
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.did.design_robust_event_study",
            params={
                "y": y,
                "treat": treat,
                "time": time,
                "id": id,
                "leads": leads,
                "lags": lags,
                "cluster": cluster,
                "alpha": alpha,
                "parity": parity,
                "crit_dist": crit_dist,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result


CausalResult._CITATIONS["design_robust_es"] = (
    "@article{design_robust_es2026,\n"
    "  title={Design-Robust Event-Study Estimation under Staggered "
    "Adoption: Diagnostics, Sensitivity, and Orthogonalisation},\n"
    "  author={Wright, Craig S.},\n"
    "  journal={arXiv preprint arXiv:2601.18801},\n"
    "  year={2026}\n"
    "}"
)
