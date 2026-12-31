"""Mantel-Haenszel sensitivity bounds for a binary outcome (Stata ``rmhbounds``).

For a matched or stratified sample with a 0/1 outcome, the Mantel-Haenszel
statistic compares the number of treated successes with its expectation
when, within a stratum, two units may differ in their odds of treatment by
a factor of at most ``Gamma`` [@rosenbaum2002observational]. At the two
extremes the hidden bias is perfectly aligned with the outcome: successes
are ``Gamma`` times more likely to be treated (the effect is overestimated,
``Q_mh+``) or ``Gamma`` times less likely (underestimated, ``Q_mh-``).

In stratum ``s`` with ``N_s`` units, ``n_s`` treated and ``m_s`` successes,
the treated success count follows Fisher's noncentral hypergeometric
distribution with odds ``Gamma`` (``+``) or ``1 / Gamma`` (``-``). With
``Y`` the observed number of treated successes and ``E``, ``V`` the summed
exact stratum moments,

    Q_mh = (|Y - E| - 0.5) / sqrt(V),     p_mh = 1 - Phi(Q_mh).

These are the refined bounds of Stata ``rmhbounds`` (exact moments, no cap
on the number of strata), which refine Becker and Caliendo's ``mhbounds``
(large-sample moments).
"""

from __future__ import annotations

import warnings
from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import refuse_weights, require_columns
from ..exceptions import AssumptionWarning, DataInsufficient, MethodIncompatibility
from ._sens_engine import fnch_moments
from .rosenbaum_strata import SensitivityTestResult

__all__ = ["mhbounds"]


def _binary(values: pd.Series, name: str) -> np.ndarray:
    try:
        arr = values.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"mhbounds: {name} must be a 0/1 numeric column.",
            recovery_hint=f"Recode {name} as 0/1.",
        ) from exc
    if not np.isin(arr, (0.0, 1.0)).all():
        raise MethodIncompatibility(
            f"mhbounds: {name} must take only the values 0 and 1.",
            recovery_hint=f"Recode {name} as 0/1; the Mantel-Haenszel bounds "
            "are for a binary outcome and a binary treatment.",
        )
    out: np.ndarray = arr.astype(int)
    return out


def mhbounds(
    data: pd.DataFrame,
    y: str,
    treat: str,
    strata: Optional[str] = None,
    *,
    gamma: Union[float, Sequence[float]] = (1.0, 1.5, 2.0),
    weights: Optional[str] = None,
    support: Optional[str] = None,
    alpha: float = 0.05,
) -> SensitivityTestResult:
    """Mantel-Haenszel bounds on the effect of a treatment on a binary outcome.

    The sensitivity analysis of Stata ``rmhbounds`` for a matched or
    stratified sample: how large must hidden bias ``Gamma`` be before the
    Mantel-Haenszel test of no effect stops being significant?

    Parameters
    ----------
    data : pd.DataFrame
        Matched or stratified sample, one row per unit.
    y : str
        0/1 outcome.
    treat : str
        0/1 treatment indicator.
    strata : str, optional
        Matched-set or stratum identifier (``stratum()``; e.g. the CEM
        strata). ``None`` treats the sample as one stratum.
    gamma : float or sequence of float, default (1.0, 1.5, 2.0)
        Values of ``Gamma >= 1``. ``Gamma = 1`` (no hidden bias) is always
        reported first, as in Stata.
    weights : str, optional
        Matching weight column (``weight()``, e.g. psmatch2 ``_weight``).
        As in ``rmhbounds``, a unit enters the analysis when its weight is
        positive; the size of the weight is not used. A missing weight
        counts as zero (an unmatched unit).
    support : str, optional
        0/1 common-support column (``support()``); units with 0 are left
        out.
    alpha : float, default 0.05
        Level for ``gamma_critical``.

    Returns
    -------
    SensitivityTestResult
        ``detail`` has one row per ``Gamma`` with columns ``Gamma``,
        ``Q_mh_plus``, ``Q_mh_minus``, ``p_mh_plus``, ``p_mh_minus`` (the
        columns of Stata's ``outmat``) and the expectations ``E_plus``,
        ``E_minus``. ``statistic`` is the observed number of treated
        successes; ``pvalue`` is ``p_mh_plus`` at ``Gamma = 1``;
        ``gamma_critical`` is the first listed ``Gamma`` at which
        ``p_mh_plus`` exceeds ``alpha`` (``inf`` if none does).

    Raises
    ------
    MethodIncompatibility
        For a non-binary outcome or treatment, or ``gamma < 1``.
    DataInsufficient
        When no stratum holds both a treated and a control unit with some
        variation in the outcome.

    Notes
    -----
    Strata in which everyone is treated, no one is treated, or the
    outcome does not vary contribute zero variance and are reported in
    ``diagnostics['n_strata_informative']``. ``Q_mh`` can be negative
    when ``|Y - E| < 0.5``, and ``p_mh_plus`` can fall again at large
    ``Gamma`` once the bound on the effect changes sign (the Remarks of
    the ``rmhbounds`` help file). Rows with a missing value in a column
    used are dropped with a warning.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> s = rng.integers(0, 10, 600)
    >>> d = rng.binomial(1, 0.3, 600)
    >>> yv = rng.binomial(1, 0.3 + 0.2 * d)
    >>> df = pd.DataFrame({'y': yv, 'd': d, 's': s})
    >>> res = sp.mhbounds(df, 'y', 'd', 's', gamma=[1.5, 2.0])
    >>> res.detail['Gamma'].tolist()
    [1.0, 1.5, 2.0]
    >>> bool(res.detail['p_mh_plus'].iloc[0] < 0.05)
    True
    """
    if not 0 < alpha < 1:
        raise MethodIncompatibility(
            "mhbounds: alpha must lie strictly between 0 and 1."
        )
    gammas = np.atleast_1d(np.asarray(gamma, dtype=float))
    if gammas.size == 0 or not np.all(np.isfinite(gammas)) or (gammas < 1).any():
        raise MethodIncompatibility(
            "mhbounds: every gamma must be a finite number >= 1.",
            recovery_hint="Pass e.g. gamma=[1.25, 1.5, 2].",
        )
    gammas = np.concatenate([[1.0], gammas[gammas != 1.0]])
    cols = [y, treat] + [c for c in (strata, weights, support) if c is not None]
    require_columns(data, cols, function="mhbounds")
    # a missing matching weight marks an unmatched unit (psmatch2), not a
    # missing value
    need = [c for c in cols if c != weights]
    d = data[cols].dropna(subset=need)
    if len(d) < len(data):
        warnings.warn(
            f"mhbounds: dropped {len(data) - len(d)} rows with a missing value.",
            UserWarning,
            stacklevel=2,
        )
    keep = np.ones(len(d), dtype=bool)
    if weights is not None:
        wv = d[weights].to_numpy(dtype=float)
        refuse_weights(wv, f"weights {weights!r}", "mhbounds")
        wv = np.nan_to_num(wv, nan=0.0)
        if (wv == 0).any():
            warnings.warn(
                f"mhbounds: {int((wv == 0).sum())} row(s) with a zero or missing "
                f"weight ({weights!r}) are unmatched units and left out.",
                AssumptionWarning,
                stacklevel=2,
            )
        if not np.isin(wv, (0.0, 1.0)).all():
            warnings.warn(
                "mhbounds: only whether a weight is positive is used (as in "
                "Stata rmhbounds); the weight values themselves are ignored.",
                UserWarning,
                stacklevel=2,
            )
        keep &= wv > 0
    if support is not None:
        keep &= _binary(d[support], "support") == 1
    d = d.loc[keep]
    yv = _binary(d[y], "y")
    tv = _binary(d[treat], "treat")
    codes = (
        np.zeros(len(d), dtype=int)
        if strata is None
        else pd.factorize(d[strata], sort=True)[0]
    )
    n_by = np.bincount(codes)
    n1_by = np.bincount(codes, weights=tv).astype(int)
    m_by = np.bincount(codes, weights=yv).astype(int)
    informative = (n1_by > 0) & (n1_by < n_by) & (m_by > 0) & (m_by < n_by)
    if not informative.any():
        raise DataInsufficient(
            "mhbounds: no stratum holds treated and control units with "
            "both outcome values, so the Mantel-Haenszel test is undefined.",
            recovery_hint="Check the strata and the support / weight filters.",
        )
    observed = int(((tv == 1) & (yv == 1)).sum())

    def moments(odds: float) -> tuple:
        e_sum = v_sum = 0.0
        for N, n1, m in zip(n_by, n1_by, m_by):
            e1, e2 = fnch_moments(np.array([m]), int(N), int(n1), odds)
            e_sum += float(e1[0])
            v_sum += max(float(e2[0] - e1[0] ** 2), 0.0)
        return e_sum, v_sum

    rows = []
    for g in gammas:
        e_p, v_p = moments(float(g))
        e_m, v_m = moments(1.0 / float(g))
        q_p = (abs(observed - e_p) - 0.5) / np.sqrt(v_p)
        q_m = (abs(observed - e_m) - 0.5) / np.sqrt(v_m)
        rows.append(
            {
                "Gamma": float(g),
                "Q_mh_plus": float(q_p),
                "Q_mh_minus": float(q_m),
                "p_mh_plus": float(stats.norm.sf(q_p)),
                "p_mh_minus": float(stats.norm.sf(q_m)),
                "E_plus": e_p,
                "E_minus": e_m,
            }
        )
    detail = pd.DataFrame(rows)
    above = detail.loc[detail["p_mh_plus"] > alpha, "Gamma"]
    gamma_critical = float(above.iloc[0]) if len(above) else float("inf")
    info: dict[str, Any] = {
        "n_obs": int(len(d)),
        "n_treated": int(tv.sum()),
        "n_strata": int(len(n_by)),
        "n_strata_informative": int(informative.sum()),
        "treated_successes": observed,
    }
    return SensitivityTestResult(
        method="Mantel-Haenszel bounds (rmhbounds)",
        pvalue=float(detail["p_mh_plus"].iloc[0]),
        gamma=1.0,
        gamma_critical=gamma_critical,
        statistic=float(observed),
        alternative="one-sided, |Y - E|",
        alpha=float(alpha),
        detail=detail,
        diagnostics=info,
    )
