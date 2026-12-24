"""Sensitivity analysis, two-step bootstrap and target trial weights vs Stata 18.

These functions were compared with R only. Stata side:
``_fixtures/_generate_side_s4_sens_Stata.do``: ``sensemakr`` and ``evalue``
(SSC), ``bstat`` with ``estat bootstrap`` over two-step estimators refitted on
the recorded resamples, ``logit`` and ``regress [pw]``. Tolerance 1e-9
relative unless a line says otherwise.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
S = pd.read_csv(FIX / "side_s4_sens_Stata.csv", index_col="key", skipinitialspace=True)[
    "value"
]
OVB = pd.read_csv(FIX / "misc_sens_ovb.csv")
DRAWS = json.loads((FIX / "two_step_boot_draws.json").read_text(encoding="utf-8"))


def close(ours, ref, rtol=1e-9, atol=0.0):
    np.testing.assert_allclose(
        np.asarray(ours, float), np.asarray(ref, float), rtol=rtol, atol=atol
    )


def mat(key):
    idx = [k for k in S.index if k.startswith(key + "[")]
    ij = np.array([[int(v) for v in k[len(key) + 1 : -1].split(";")] for k in idx])
    out = np.full(ij.max(axis=0), np.nan)
    out[ij[:, 0] - 1, ij[:, 1] - 1] = S[idx]
    return out


# --------------------------------------------------------------- sensitivity
def test_calibrate_confounding_strength():
    args = dict(
        estimate=S["ovb.treat_coef"],
        se=S["ovb.treat_se"],
        observed_r2_outcome=S["ovb.r2y.x2"],
        observed_r2_treatment=S["ovb.r2d.x2"],
        dof=S["ovb.dof"],
        multipliers=[1, 2, 3],
    )
    cols = ["r2_treatment", "r2_outcome", "adjusted_estimate", "adjusted_se"]
    limits = ["adjusted_ci_low", "adjusted_ci_high"]
    ref = mat("ovb.bounds")
    fit = sp.calibrate_confounding_strength(ci_dof="dof-1", **args)
    close(fit.curve[cols + limits], ref[:, [2, 3, 4, 5, 7, 8]])
    close(ref[:, 6], fit.curve["adjusted_estimate"] / fit.curve["adjusted_se"])
    # the default takes the t quantile on dof, as R's ovb_bounds; Stata on
    # dof - 1 (the confounder costs one)
    default = sp.calibrate_confounding_strength(**args).curve
    close(default[cols], ref[:, 2:6])
    ratio = stats.t.ppf(0.975, S["ovb.dof"]) / stats.t.ppf(0.975, S["ovb.dof"] - 1)
    close(
        default["adjusted_ci_high"] - default["adjusted_estimate"],
        (ref[:, 8] - ref[:, 4]) * ratio,
    )
    with pytest.raises(sp.MethodIncompatibility):
        sp.calibrate_confounding_strength(ci_dof="n", **args)


def test_unified_sensitivity():
    fit = sp.regress("y ~ d + x1 + x2 + x3", data=OVB)
    dash = sp.unified_sensitivity(
        fit, treat="d", data=OVB, y="y", controls=["x1", "x2", "x3"]
    )
    close([dash.e_value_point, dash.e_value_ci], S[["ev.point", "ev.ci"]])
    close([dash.sensemakr[k] for k in ("rv_q1", "rv_qa")], S[["ovb.rv_q", "ovb.rv_qa"]])


# ------------------------------------------------------- two-step bootstrap
def _first_stage(formula):
    def step(frame):
        fit = sp.regress(formula, data=frame)
        rhs = [c for c in fit.params.index if c != "Intercept"]
        return frame.assign(dhat=fit.params["Intercept"] + frame[rhs] @ fit.params[rhs])

    return step


def _mills(frame):
    b = sp.probit("s ~ z + x", data=frame).params
    xb = b["Intercept"] + b["z"] * frame["z"] + b["x"] * frame["x"]
    kept = frame.assign(mills=stats.norm.pdf(xb) / stats.norm.cdf(xb))
    return kept[kept["s"] == 1]


BOOT = {
    # case: (step 1, step 2, names in Stata's order, tolerance)
    "rows": (
        _first_stage("d ~ z + x"),
        lambda f: sp.regress("y ~ dhat + x", data=f),
        ["dhat", "x", "Intercept"],
        1e-10,
    ),
    "cluster": (
        _mills,
        lambda f: sp.regress("y ~ d + x + mills", data=f),
        ["d", "x", "mills", "Intercept"],
        1e-7,  # two probit optimisers, small resamples
    ),
    "idcluster": (
        _first_stage("d ~ z"),
        lambda f: sp.feols("y ~ dhat | cid", data=f),
        ["dhat"],
        1e-10,
    ),
}


@pytest.mark.parametrize("case", sorted(BOOT))
def test_two_step_bootstrap(case):
    step1, step2, names, rtol = BOOT[case]
    rec = DRAWS[case]
    kw = {k: rec[k] for k in ("seed", "cluster", "idcluster") if k in rec}
    res = sp.two_step_bootstrap(
        step1, step2, pd.read_csv(FIX / "two_step_boot_data.csv"), n_boot=80, **kw
    )
    boot = res.model_info["boot_distribution"][names]
    close(res.params[names], mat(f"boot.{case}.est")[0], rtol)
    close(boot, mat(f"boot.{case}.rep"), rtol)
    V = mat(f"boot.{case}.V")
    order = [list(res.params.index).index(n) for n in names]
    ours = np.asarray(res.data_info["var_cov"])[np.ix_(order, order)]
    close(ours, V, rtol, atol=rtol * V.max())
    close(res.std_errors[names], np.sqrt(np.diag(V)), rtol)
    # estat bootstrap averages the two order statistics around B * p when that
    # is an integer; the default interval is R's quantile(type = 7)
    data = pd.read_csv(FIX / "two_step_boot_data.csv")
    res = sp.two_step_bootstrap(step1, step2, data, n_boot=80, quantile_type=2, **kw)
    ends = res.model_info["percentile_ci"].loc[names].T
    close(ends, mat(f"boot.{case}.ci"), rtol)
    with pytest.raises(sp.MethodIncompatibility):
        sp.two_step_bootstrap(step1, step2, data, quantile_type=6)


# ------------------------------------------------------------- target trials
@pytest.mark.parametrize("case", ["none", "ipw", "stab"])
def test_target_trial_emulate(case):
    data = pd.read_csv(FIX / "tte_point.csv")
    w = None
    if case != "none":
        ref = pd.DataFrame(mat("tte.w"), columns=["id", "ipw", "stab"]).set_index("id")
        w = data["id"].map(ref[case]).fillna(1.0).to_numpy()
    protocol = sp.target_trial_protocol(
        eligibility="age >= 45 and ldl > 110",
        treatment_strategies=["treat", "no treat"],
        assignment="observational emulation",
        time_zero="baseline",
        followup_end="end of study",
        outcome="Y",
    )
    args = dict(outcome_col="Y", treatment_col="A", weights=w)
    fit = sp.target_trial_emulate(protocol, data, **args, vce="hc1")
    close([fit.estimate, fit.se], S[[f"tte.{case}.b", f"tte.{case}.hc1"]])
    # the default is HC0: regress, vce(robust) without its factor n / (n - 2)
    fit = sp.target_trial_emulate(protocol, data, **args)
    close([fit.estimate, fit.se], S[[f"tte.{case}.b", f"tte.{case}.se"]])
    with pytest.raises(sp.MethodIncompatibility):
        sp.target_trial_emulate(protocol, data, **args, vce="hc2")


@pytest.mark.parametrize("stabilize, column", [(False, "w_un"), (True, "w_st")])
def test_clone_censor_weight(stabilize, column):
    res = sp.clone_censor_weight(
        pd.read_csv(FIX / "ccw_panel.csv"),
        id_col="id",
        time_col="time",
        treatment_col="treat",
        strategies={
            "always": lambda g: g["treat"].to_numpy() == 1,
            "never": lambda g: g["treat"].to_numpy() == 0,
        },
        censor_covariates=["L", "age"],
        stabilize=stabilize,
    )
    for strategy, got in res.cloned_data.groupby("_strategy"):
        ref = pd.DataFrame(
            mat(f"ccw.{strategy}"), columns=["id", "time", "w_un", "w_st"]
        )
        got = got.sort_values(["id", "time"])
        close(got[["id", "time"]], ref[["id", "time"]], rtol=0)
        close(got["_ipcw"], ref[column])
