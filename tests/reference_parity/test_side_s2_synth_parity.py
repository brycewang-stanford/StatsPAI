"""Synthetic-control functions against Stata; their other reference is R.

Generator: ``_fixtures/_generate_side_s2_synth_Stata.do`` -- ``synth``,
``synth_runner``, ``allsynth`` and ``sdid`` -- and
``_generate_side_s2_scest_Stata.do`` -- ``scdata`` / ``scest`` 4.0.0.

``synth`` rounds the unit weights to three decimals before it forms the
synthetic path. The tests therefore hold every one of our weights to the
printed three decimals, and Stata's gap path to our data times the rounded
weights at 1e-7 (the paths are stored in single precision by ``synth``);
our own numbers, from the unrounded weights, differ by that rounding only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.synth.sensitivity import _fit_scm_core

FIX = Path(__file__).parent / "_fixtures"
S = pd.read_csv(
    FIX / "side_s2_synth_Stata.csv",
    index_col="key",
    skipinitialspace=True,
    na_values=["."],
)["value"].astype(float)


def ref(key):
    if key in S.index:
        return float(S[key])
    k = [i for i in S.index if i.startswith(f"{key}[")]
    assert k, key
    return S[k].to_numpy()


def close(ours, want, rtol=1e-9, atol=0.0):
    ours = np.asarray(ours, float).ravel()
    np.testing.assert_allclose(ours, np.ravel(want), rtol=rtol, atol=atol)


SCM = pd.read_csv(FIX / "synth_rest_scm.csv")
WIDE = SCM.pivot(index="time", columns="unit", values="y")
BASE = dict(outcome="y", unit="unit", time="time", treatment_time=15)


def rounded_fit(key, treated, wide, weights):
    """Our weights are Stata's to its three decimals, and so is the path.

    Returns Stata's gap path with the rounding of the weights undone.
    """
    w = ref(f"{key}.w").reshape(-1, 2)
    donors = w[:, 0].astype(int).tolist()
    ours = np.array([float(weights[j]) for j in donors])
    assert np.abs(ours - w[:, 1]).max() < 0.5e-3 + 1e-6
    gap = wide[treated].to_numpy() - wide[donors].to_numpy() @ w[:, 1]
    stata = ref(f"{key}.gap")
    close(gap, stata, rtol=0, atol=1e-6)
    return stata + wide[donors].to_numpy() @ (w[:, 1] - ours)


def _weights(data, treated):
    fit = _fit_scm_core(data, treated_unit=treated, **BASE)
    donors = sorted(u for u in data["unit"].unique() if u != treated)
    return dict(zip(donors, fit["weights"])), fit


def test_synth_donor_sensitivity_synth():
    subsets = pd.read_csv(FIX / "synth_rest_donor_subsets.csv")
    out = sp.synth_donor_sensitivity(
        SCM, treated_unit=1, k=6, n_samples=len(subsets), seed=7, **BASE
    )
    for i, donors in enumerate(subsets["donors"]):
        units = [int(u) for u in donors.split(",")]
        assert out["donors_used"].iloc[i] == donors
        sub = SCM[SCM["unit"].isin([1, *units])]
        w, fit = _weights(sub, 1)
        close(out["att"].iloc[i], fit["att"])
        close(out["pre_rmse"].iloc[i], fit["pre_rmse"])
        gap = rounded_fit(f"sub.{i}", 1, WIDE, w)
        close(out["att"].iloc[i], gap[14:].mean(), rtol=1e-6)
        close(out["pre_rmse"].iloc[i], np.sqrt((gap[:14] ** 2).mean()), rtol=1e-6)


def test_synth_rmspe_filter_synth():
    """Every placebo fit and its RMSPE ratio against ``synth``."""
    out = sp.synth_rmspe_filter(
        SCM, treated_unit=1, placebo_pool="exclude_treated", thresholds=[5.0], **BASE
    )
    pl = out.attrs["placebos"].set_index("unit")
    pool = SCM[SCM["unit"] != 1]
    for u in range(1, 11):
        w, fit = _weights(SCM if u == 1 else pool, u)
        gap = rounded_fit(f"pl.{u}", u, WIDE, w)
        pre, post = (np.sqrt((g**2).mean()) for g in (gap[:14], gap[14:]))
        ratio = out.attrs["treated_ratio"] if u == 1 else pl.loc[u, "ratio"]
        ours_pre = fit["pre_rmse"] if u == 1 else pl.loc[u, "pre_rmspe"]
        close(ours_pre, pre, rtol=1e-6)
        close(ratio, post / pre, rtol=1e-6)


@pytest.mark.parametrize("treated", [1, 5])
def test_synth_rmspe_filter_synth_runner(treated):
    """pre_limit_mult(): how many placebos stay, and the rank of the ratio.

    synth_runner reports the share of the placebos whose ratio reaches the
    treated unit's, sp.synth_rmspe_filter counts the treated unit as well:
    p = (1 + n p_std) / (1 + n).
    """
    limits = [1.5, 2.0, 5.0]
    out = sp.synth_rmspe_filter(
        SCM,
        treated_unit=treated,
        placebo_pool="exclude_treated",
        thresholds=limits,
        **BASE,
    )
    for row, lim in zip(out.itertuples(), ("1.5", "2", "5")):
        n = ref(f"run.{treated}.{lim}.n")
        assert row.n_placebos == n
        close(row.pvalue, (1 + n * ref(f"run.{treated}.{lim}.pstd")) / (1 + n))


def test_demeaned_synth_allsynth():
    df = pd.read_csv(FIX / "did_synth_synthvar_single.csv")
    r = sp.demeaned_synth(
        df, "y", "unit", "time", treated_unit=1, treatment_time=21, placebo=False
    )
    w = r.model_info["weights"].set_index("unit")["weight"].to_dict()
    wide = df.pivot(index="time", columns="unit", values="y")
    wide = wide - wide.loc[:20].mean()
    w = {j: w.get(j, 0.0) for j in wide.columns}
    gap = rounded_fit("dm", 1, wide, w)
    ours = r.model_info["gap_table"]["gap"].to_numpy()
    close(ours, gap, rtol=0, atol=1e-6)
    close(r.estimate, gap[20:].mean(), rtol=1e-6)


SDP = pd.read_csv(FIX / "dec20_synth_panel.csv")
SDKW = dict(y="y", unit="unit", time="time", treat_unit="T", treat_time=25)


@pytest.mark.parametrize("method", ["sdid", "sc", "did"])
def test_synthdid_placebo_sdid(method):
    """In time and in space.

    The placebo in time keeps the regularisation of the original fit, as
    synthdid::synthdid_placebo does; sdid derives one from the shortened panel
    unless it is given (0.3% in the estimate here).
    """
    out = sp.synthdid_placebo(SDP, method=method, kind="time", **SDKW)
    assert out.attrs["placebo_pre_periods"] == ref("sd.T0p")
    kept = "_kept" if method == "sdid" else ""
    close(out["estimate"], ref(f"sd.time.{method}{kept}"))
    out = sp.synthdid_placebo(
        SDP, method=method, kind="unit", n_reps=2, seed=0, **SDKW
    ).set_index("unit")
    assert len(out) == 8
    for u in out.index:
        close(out.loc[u, "estimate"], ref(f"sd.unit.{method}.{u}"))


def test_sequential_sdid_sdid():
    """sdid on each cohort's sub-panel, jackknife standard errors."""
    df = pd.read_csv(FIX / "synth_rest_stag.csv")
    r = sp.sequential_sdid(
        df,
        outcome="y",
        unit="unit",
        time="time",
        cohort="cohort",
        se_method="jackknife",
    )
    assert r.detail["cohort"].tolist() == [6, 9, 12]
    for row in r.detail.itertuples():
        att, se, g = ref(f"sq.{row.cohort}")
        assert g == row.cohort
        close([row.att, row.se], [att, se], rtol=1e-8)


SC = pd.read_csv(
    FIX / "side_s2_scest_Stata.csv",
    index_col="key",
    skipinitialspace=True,
    na_values=["."],
)["value"].astype(float)


def sc(key):
    return SC[[i for i in SC.index if i.startswith(f"{key}[")]].to_numpy()


GER = pd.read_csv(FIX / "did_synth_scpi_germany.csv")
GERKW = dict(
    outcome="gdp",
    unit="country",
    time="year",
    treated_unit="West Germany",
    treatment_time=1991,
)


@pytest.mark.parametrize("name", ["simplex", "lasso", "ridge", "ols", "L1-L2"])
def test_scest_scest(name):
    """Five constraint sets on the German panel.

    scest hands all but the lasso to an iterative solver. Its point is
    feasible and never better than ours; the weights are as close as that gap
    in the objective allows (strong convexity), and the post-period path
    agrees at 1e-7, for the ridge ball at 2e-6.
    """
    key = "ger." + name.replace("-", "")
    est = sp.scest(GER, **GERKW, w_constr=name)
    w, theirs = np.asarray(est["weights"]), sc(f"{key}.w")
    spec = est["w_constr_spec"]
    if name != "ols":
        close(spec["Q"], sc(f"{key}.Qstar"), rtol=1e-12)
    data = sp.scdata(GER, **GERKW)
    A, B = np.asarray(data["A"]), np.asarray(data["B"])

    def loss(v):
        return float(np.sum((A - B @ v) ** 2))

    if name == "ridge":
        assert np.linalg.norm(theirs) <= spec["Q"] * (1 + 1e-7)
    gap = loss(theirs) - loss(w)
    assert -1e-12 * loss(w) < gap < 1e-6 * loss(w)
    curvature = np.linalg.eigvalsh(B.T @ B).min()
    assert np.linalg.norm(w - theirs) <= np.sqrt(max(gap, 0) / curvature) + 1e-9
    rtol = 2e-6 if name == "ridge" else 1e-7
    close(est["Y_synth_post"], sc(f"{key}.Y_post_fit"), rtol=rtol)


def test_robust_synth_scest():
    """Unconstrained weights with an intercept: scest name(ols), constant."""
    df = pd.read_csv(FIX / "did_synth_synthvar_single.csv")
    r = sp.robust_synth(
        df,
        "y",
        "unit",
        "time",
        treated_unit=1,
        treatment_time=21,
        variant="unconstrained",
        l2_penalty=0.0,
        placebo=False,
    )
    w = r.model_info["weights"].set_index("unit")["weight"].sort_index()
    close(w, sc("rob.w"), rtol=1e-6)
    close(r.model_info["intercept"], sc("rob.r"), rtol=1e-6)
    path = np.r_[sc("rob.Y_pre_fit"), sc("rob.Y_post_fit")]
    close(r.model_info["Y_synth"], path, rtol=1e-6)
