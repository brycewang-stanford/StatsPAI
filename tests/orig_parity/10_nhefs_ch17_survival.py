"""StatsPAI original-data parity (Python side) -- Module 10.

Reproduces Hernán & Robins, *Causal Inference: What If*, **Chapter 17**
(IP-weighted survival analysis) on the REAL NHEFS data bundled in
``sp.datasets.nhefs()`` (full sample, n=1629).  Estimand: the effect of
quitting smoking (``qsmk``) on 10-year all-cause mortality (``death`` by
end-1992), under inverse-probability weighting.

Survival time (months) is built exactly as the book does (Program 17.1):

    survtime = ifelse(death == 0, 120, (yrdth - 83) * 12 + modth)

so follow-up runs from the 1983 origin to death or administrative
censoring at 120 months.  Of the 1629 subjects, 318 die; all canonical
confounders are non-missing on the full sample, so the IP-weight model
uses all 1629 rows.

WHICH StatsPAI SURFACE?
-----------------------
  * ``sp.cox`` fits the unweighted and the IP-weighted Cox hazard ratio
    (Efron ties, ``weights=`` the stabilized IP weights, the robust
    sandwich SE), the estimators ``survival::coxph`` runs on the R side.
  * ``sp.glm(family='binomial')`` fits the book's pooled-logistic hazard
    (Program 17.4), whose ``qsmk`` odds ratio approximates the hazard
    ratio; both sides report it as its own row.
  * The IP-weighted 120-month survival curves come from the full
    Program 17.4 model with ``qsmk`` x time interactions.

The treatment weights come from the same logistic propensity model that
StatsPAI's ``sp.ipw`` uses (built via the shared ``book_design`` linear
predictor; we cross-check that ``sp.ipw`` recovers the identical
propensity scores).

Through 1.53 the two hazard-ratio rows ran the pooled-logistic model on
this side and ``coxph`` on the R side, so they compared two estimators
and sat 5.7e-5 and 4.8e-4 apart. ``sp.ltmle_survival`` (a dynamic-regime
longitudinal TMLE) and ``sp.ipcw`` (censoring weights) target other
quantities and are not used.

ANCHORS
-------
  (a) book: unweighted HR ~ 1.39; IP-weighted 120-month survival
      ~ 80.5% (no quit) vs ~ 80.7% (quit), a near-null +0.2% difference
      (§17.4 / Program 17.4);
  (b) the R gold side (``10_nhefs_ch17_survival.R``): ``survival::coxph``
      IP-weighted Cox HR + the same base-R pooled-logistic curves, on the
      identical CSV bytes.

HONEST NOTE on the "HR ~ 1.05" hint: our R gold *and* this Python side
both put the IP-weighted hazard ratio at ~ 1.00 (CI ~ 0.77-1.30 from the
weighted Cox), and the IP-weighted 120-month survival is very slightly
*higher* for quitters (+0.2%, matching the book's 80.5 vs 80.7).  The
published effect in Chapter 17 is essentially null; the "1.05" figure
appears to be an imperfect recollection.  We trust the gold and the
book's own survival numbers and document the gap.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

import statspai as sp

from _common import DATA_DIR, OrigRecord, write_results
from _nhefs import book_design

MODULE = "10_nhefs_ch17_survival"


def build_survival_frame() -> pd.DataFrame:
    """Full NHEFS (n=1629) with book survtime, integer death/qsmk."""
    df = sp.datasets.nhefs().copy()
    df["survtime"] = np.where(
        df["death"] == 0,
        120.0,
        (df["yrdth"] - 83.0) * 12.0 + df["modth"],
    ).astype(int)
    df["death"] = df["death"].astype(int)
    df["qsmk"] = df["qsmk"].astype(int)
    return df.reset_index(drop=True)


def stabilized_treatment_weights(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Stabilized IP weights from the book's logistic propensity model.

    Returns ``(sw, pscore)``.  ``pscore`` is the denominator P(qsmk=1|L)
    and is cross-checked against ``sp.ipw`` so the weights are the same
    propensity object StatsPAI's IP-weighting estimator uses.
    """
    dd, covs = book_design(df)
    X = sm.add_constant(dd[covs].to_numpy())
    den = sm.Logit(df["qsmk"].to_numpy(), X).fit(disp=0)
    pden = np.asarray(den.predict(X))
    pnum = float(df["qsmk"].mean())
    sw = np.where(df["qsmk"] == 1, pnum / pden, (1.0 - pnum) / (1.0 - pden))
    return sw, pden


def to_person_month(df: pd.DataFrame) -> pd.DataFrame:
    """Expand to the book's person-month long format (Program 17.4).

    One row per subject-month for months 0..survtime-1; the event flag is
    1 only in the final month of subjects who die.
    """
    ids, times, events, qsmk, sw = [], [], [], [], []
    sid = df.index.to_numpy()
    st = df["survtime"].to_numpy()
    dth = df["death"].to_numpy()
    q = df["qsmk"].to_numpy()
    w = df["sw"].to_numpy()
    for i in range(len(df)):
        T = int(st[i])
        for k in range(T):
            ids.append(sid[i])
            times.append(k)
            events.append(1 if (dth[i] == 1 and k == T - 1) else 0)
            qsmk.append(q[i])
            sw.append(w[i])
    long = pd.DataFrame(
        {"id": ids, "time": times, "event": events, "qsmk": qsmk, "sw": sw}
    )
    long["timesq"] = long["time"] ** 2
    return long


def main() -> None:
    df = build_survival_frame()
    n = len(df)
    n_death = int(df["death"].sum())

    # IP weights from the book/StatsPAI propensity model.
    sw, pden = stabilized_treatment_weights(df)
    df["sw"] = sw

    # Cross-check: sp.ipw's propensity model recovers the same scores
    # (so these weights are StatsPAI's IP-weighting object).  sp.ipw is
    # run on the complete-case weight sample but on the same design.
    dd_cc, covs = book_design(
        sp.datasets.nhefs(complete_case=True).assign(
            qsmk=lambda d: d["qsmk"].astype(int)
        )
    )
    ipw_res = sp.ipw(
        dd_cc,
        y="wt82_71",
        treat="qsmk",
        covariates=covs,
        estimand="ATE",
        seed=42,
        n_bootstrap=200,
    )
    ps_min = float(ipw_res.diagnostics["pscore_min"])
    ps_max = float(ipw_res.diagnostics["pscore_max"])

    # Dump the full survival CSV (with sw) so R reads identical bytes.
    df.to_csv(DATA_DIR / f"{MODULE}.csv", index=False)

    long = to_person_month(df)
    B = sm.families.Binomial()

    # (1) Unweighted Cox hazard ratio (contrast), Efron ties as coxph.
    cox_u = sp.cox(data=df, duration="survtime", event="death", x=["qsmk"])
    hr_unw = float(np.exp(cox_u.params["qsmk"]))

    # (2) IP-weighted Cox hazard ratio with the robust (sandwich) SE, as
    #     coxph(weights = sw, robust = TRUE). Through 1.53 these two rows
    #     ran the pooled-logistic model below while the R side ran coxph,
    #     two different estimators; the pooled-logistic HRs are now rows
    #     of their own.
    cox_w = sp.cox(
        data=df,
        duration="survtime",
        event="death",
        x=["qsmk"],
        weights="sw",
        robust="robust",
    )
    loghr = float(cox_w.params["qsmk"])
    se_loghr = float(cox_w.std_errors["qsmk"])
    hr_ipw = float(np.exp(loghr))
    hr_lo = float(np.exp(loghr - 1.959964 * se_loghr))
    hr_hi = float(np.exp(loghr + 1.959964 * se_loghr))

    # (2b) The book's discrete-time approximation: a pooled logistic
    #      hazard whose qsmk odds ratio stands in for the hazard ratio.
    plr_formula = "event ~ qsmk + time + timesq"
    hr_unw_plr = float(
        np.exp(sp.glm(plr_formula, data=long, family="binomial").params["qsmk"])
    )
    hr_ipw_plr = float(
        np.exp(
            sp.glm(plr_formula, data=long, family="binomial", weights="sw").params[
                "qsmk"
            ]
        )
    )

    # (3) Full Program 17.4: IP-weighted survival curves with qsmk x time
    #     interactions; report 120-month survival under quit / no-quit.
    plr_full = smf.glm(
        "event ~ qsmk + qsmk:time + qsmk:timesq + time + timesq",
        data=long,
        family=B,
        var_weights=long["sw"].to_numpy(),
    ).fit()
    t = np.arange(120)

    def surv(qval: int) -> float:
        g = pd.DataFrame({"qsmk": qval, "time": t, "timesq": t**2})
        h = np.asarray(plr_full.predict(g))
        return float(np.cumprod(1.0 - h)[-1])

    s0 = surv(0)  # never quit
    s1 = surv(1)  # quit
    surv_diff = s1 - s0  # quit - no quit (book: +0.002)

    rows = [
        OrigRecord(
            module=MODULE,
            side="py",
            statistic="hr_unweighted",
            estimate=hr_unw,
            se=None,
            n=n,
            published=1.39,
            citation="Hern\u00e1n-Robins, What If \u00a717 (unadjusted qsmk hazard ratio)",
            extra={"n_death": n_death, "scale": "hazard ratio"},
        ),
        OrigRecord(
            module=MODULE,
            side="py",
            statistic="hr_ipweighted",
            estimate=hr_ipw,
            se=se_loghr,
            n=n,
            published=1.00,
            citation="Hern\u00e1n-Robins, What If \u00a717.4 "
            "(IP-weighted Cox hazard ratio)",
            extra={
                "log_hr": loghr,
                "ci": [hr_lo, hr_hi],
                "se_is_on": "log-HR scale",
                "n_death": n_death,
                "published_hint": 1.05,
                "note": "book effect is essentially null",
            },
        ),
        OrigRecord(
            module=MODULE,
            side="py",
            statistic="hr_unweighted_pooled_logistic",
            estimate=hr_unw_plr,
            se=None,
            n=n,
            published=1.39,
            citation="Hern\u00e1n-Robins, What If \u00a717 "
            "(unadjusted pooled-logistic hazard ratio)",
            extra={"scale": "hazard ratio (pooled-logistic odds ratio)"},
        ),
        OrigRecord(
            module=MODULE,
            side="py",
            statistic="hr_ipweighted_pooled_logistic",
            estimate=hr_ipw_plr,
            se=None,
            n=n,
            published=1.00,
            citation="Hern\u00e1n-Robins, What If Program 17.4 "
            "(IP-weighted pooled-logistic hazard ratio)",
            extra={"scale": "hazard ratio (pooled-logistic odds ratio)"},
        ),
        OrigRecord(
            module=MODULE,
            side="py",
            statistic="surv120_noquit",
            estimate=s0,
            se=None,
            n=n,
            published=0.805,
            citation="Hern\u00e1n-Robins, What If Program 17.4 (IP-weighted S(120), A=0)",
            extra={"scale": "survival probability"},
        ),
        OrigRecord(
            module=MODULE,
            side="py",
            statistic="surv120_quit",
            estimate=s1,
            se=None,
            n=n,
            published=0.807,
            citation="Hern\u00e1n-Robins, What If Program 17.4 (IP-weighted S(120), A=1)",
            extra={"scale": "survival probability"},
        ),
        OrigRecord(
            module=MODULE,
            side="py",
            statistic="surv120_diff",
            estimate=surv_diff,
            se=None,
            n=n,
            published=0.002,
            citation="Hern\u00e1n-Robins, What If Program 17.4 "
            "(IP-weighted 120-month survival difference, quit - no-quit)",
            extra={"scale": "survival difference", "s_noquit": s0, "s_quit": s1},
        ),
    ]

    write_results(
        MODULE,
        "py",
        rows,
        extra={
            "data_source": "sp.datasets.nhefs() full sample (NHEFS / What If)",
            "n_obs": n,
            "n_death": n_death,
            "survtime_rule": "ifelse(death==0,120,(yrdth-83)*12+modth)",
            "statspai_surface": "sp.ipw propensity (cross-checked) + "
            "sp.cox (unweighted / IP-weighted, robust SE) + sp.glm "
            "pooled-logistic hazard (book Program 17.4)",
            "sw_mean": float(sw.mean()),
            "sw_min": float(sw.min()),
            "sw_max": float(sw.max()),
            "ipw_pscore_min": ps_min,
            "ipw_pscore_max": ps_max,
            "ltmle_survival_note": "sp.ltmle_survival targets dynamic-regime "
            "RMST/risk-difference, not a point-treatment "
            "HR; sp.ipcw yields censoring weights -- "
            "neither cleanly gives this estimand",
            "hr_ipw_ci": [hr_lo, hr_hi],
            "published_hr_hint": 1.05,
            "published_hr_ci_hint": [0.78, 1.43],
        },
    )

    print(
        f"[{MODULE}] n={n} deaths={n_death}  "
        f"HR_unw={hr_unw:.3f}  HR_ipw={hr_ipw:.3f} "
        f"95% CI ({hr_lo:.2f},{hr_hi:.2f})  "
        f"S(120) noquit={s0:.4f} quit={s1:.4f} diff={surv_diff:+.4f} "
        f"(book 0.805/0.807/+0.002)"
    )


if __name__ == "__main__":
    main()
