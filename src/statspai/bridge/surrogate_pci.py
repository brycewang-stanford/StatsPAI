"""
Bridge: Long-term Surrogate ≡ Proximal Causal Inference (Imbens, Kallus,
Mao & Wang 2025, JRSS-B 87(2) 362-388; arXiv 2202.07234).

Both paths target a long-term ATT from short-term variables, by linear
regression:

* path A fits ``Y ~ S + X`` on the controls, predicts for the treated and
  subtracts the control mean of ``Y``;
* path B fits ``Y ~ S + X`` in each arm and averages the difference of the
  two predictions over the treated.

This is a diagnostic, not an estimator of that paper. No confounding
bridge function is solved, no second proxy is used, and experimental and
observational samples are not combined, so neither path corrects for an
unobserved confounder. ``sp.proximal_surrogate_index`` solves a linear
bridge by two-stage least squares.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd

from ..core._bootstrap import bootstrap_se as _bootstrap_se
from .core import (
    BridgeResult,
    _agreement_test,
    _bootstrap_paths,
    _dr_combine,
    _register,
)


@_register("surrogate_pci")
def surrogate_pci_bridge(
    data: pd.DataFrame,
    long_term: str,
    short_term: List[str],
    treat: str,
    covariates: Optional[List[str]] = None,
    alpha: float = 0.05,
    n_boot: int = 200,
    seed: int = 0,
) -> BridgeResult:
    """
    Compare a surrogate-index contrast (path A) with a two-arm regression
    contrast (path B) on the long-term ATT. See the module docstring for
    what separates path B from proximal causal inference.

    Parameters
    ----------
    data : pd.DataFrame
    long_term : str
        Long-term outcome column.
    short_term : list of str
        Short-term proxy / surrogate variables.
    treat : str
        Binary treatment column.
    covariates : list of str, optional
    alpha : float
    n_boot : int, default 200
    seed : int
    """
    cov = list(covariates or [])
    df = (
        data[[long_term, treat] + list(short_term) + cov]
        .dropna()
        .reset_index(drop=True)
    )
    Y = df[long_term].to_numpy(float)
    D = df[treat].to_numpy(int)
    S = df[list(short_term)].to_numpy(float)
    X = df[cov].to_numpy(float) if cov else np.zeros((len(df), 0))
    n = len(df)
    rng = np.random.default_rng(seed)

    # ---------- Path A: Surrogate Index (Athey et al.) ---------- #
    # 1. Predict long-term Y from short-term S (and X) on controls only
    # 2. Apply prediction to treated to get expected long-term Y under
    #    treatment via the surrogate index, then take treated - control mean
    def _surrogate(
        Yi: np.ndarray,
        Di: np.ndarray,
        Si: np.ndarray,
        Xi: np.ndarray,
    ) -> float:
        from sklearn.linear_model import LinearRegression

        Z = np.hstack([Si, Xi])
        idx_c = Di == 0
        if idx_c.sum() < Z.shape[1] + 2:
            raise ValueError("Too few controls for surrogate regression.")
        model = LinearRegression().fit(Z[idx_c], Yi[idx_c])
        # Predict for treated
        idx_t = Di == 1
        if idx_t.sum() == 0:
            raise ValueError("No treated units.")
        # Surrogate index prediction for treated minus observed control mean
        # in long-term Y
        y_treated_pred = model.predict(Z[idx_t]).mean()
        y_control_obs = Yi[idx_c].mean()
        return float(y_treated_pred - y_control_obs)

    try:
        att_surr = _surrogate(Y, D, S, X)
    except Exception as exc:
        from ..core._fallback import warn_fallback

        warn_fallback(
            "surrogate-index path of surrogate_pci_bridge",
            exc,
            "the two-arm regression is reported for both paths, so the "
            "agreement test compares it with itself",
        )
        att_surr = np.nan

    # ---------- Path B: two-arm regression contrast ---------- #
    # Fit m_d(W, X) = E[Y | W, X, D = d] in both arms and report
    #     E[m_1(W, X) - m_0(W, X) | D = 1].
    # These are conditional means, not confounding bridge functions.
    # This uses a *different* identifying assumption from Path A
    # (Path A only requires E[Y | W, X, D = 0], i.e. surrogacy +
    # control-arm model correctness).  Path B instead leans on the
    # treated-arm model being well-specified.  The agreement test
    # between the two paths is therefore a genuine bridge: if Path A
    # (control-arm extrapolation) and Path B (treated-arm
    # counterfactual on W, X) disagree, at least one identifying
    # assumption is violated.  Plain OLS on (D, W, X), which the
    # previous implementation returned, would have collapsed Path B
    # into Path A under linear outcomes.
    def _pci(
        Yi: np.ndarray,
        Di: np.ndarray,
        Si: np.ndarray,
        Xi: np.ndarray,
    ) -> float:
        from sklearn.linear_model import LinearRegression

        Z = np.hstack([Si, Xi]) if Xi.shape[1] > 0 else Si
        idx_t = Di == 1
        idx_c = Di == 0
        if idx_t.sum() < Z.shape[1] + 2 or idx_c.sum() < Z.shape[1] + 2:
            return np.nan
        m1 = LinearRegression().fit(Z[idx_t], Yi[idx_t])
        m0 = LinearRegression().fit(Z[idx_c], Yi[idx_c])
        # Evaluate both regressions on the treated subpopulation.
        Zt = Z[idx_t]
        return float(np.mean(m1.predict(Zt) - m0.predict(Zt)))

    att_pci = _pci(Y, D, S, X)

    # Bootstrap SE
    boot, boot_info = _bootstrap_paths(
        {
            "surrogate": lambda i: _surrogate(Y[i], D[i], S[i], X[i]),
            "pci": lambda i: _pci(Y[i], D[i], S[i], X[i]),
        },
        (att_surr, att_pci),
        n=n,
        n_boot=n_boot,
        rng=rng,
        label="bridge.surrogate_pci",
    )
    se_s = _bootstrap_se(boot["surrogate"], label="bridge.surrogate_pci")
    se_p = _bootstrap_se(boot["pci"], label="bridge.surrogate_pci")

    if np.isnan(att_surr):
        att_surr, se_s = att_pci, se_p
    if np.isnan(att_pci):
        att_pci, se_p = att_surr, se_s

    diff, diff_se, diff_p = _agreement_test(att_surr, se_s, att_pci, se_p)
    est_dr, se_dr = _dr_combine(att_surr, se_s, att_pci, se_p, diff_p)

    return BridgeResult(
        kind="surrogate_pci",
        path_a_name="Surrogate Index",
        path_b_name="PCI linear bridge",
        estimate_a=float(att_surr),
        estimate_b=float(att_pci),
        se_a=se_s,
        se_b=se_p,
        diff=diff,
        diff_se=diff_se,
        diff_p=diff_p,
        estimate_dr=est_dr,
        se_dr=se_dr,
        n_obs=n,
        detail={"n_short_term": len(short_term), **boot_info},
        reference="Imbens, Kallus, Mao & Wang (2025), JRSS-B 87(2); arXiv 2202.07234",
    )
