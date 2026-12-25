"""Options that no comparison had used: marginal effects, small-sample
corrections, HonestDiD directions, balance tables and sensitivity bounds,
against R on the same rows (``_fixtures/_generate_option_gaps_effects_R.R``).
"""

from __future__ import annotations

import functools
import json
import pathlib
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = pathlib.Path(__file__).resolve().parent / "_fixtures"
R = json.loads((FIX / "option_gaps_effects_R.json").read_text(encoding="utf-8"))
D = pd.read_csv(FIX / "option_gaps_ldv.csv")


def close(got: Any, want: Any, rtol: float = 1e-6, atol: float = 1e-9) -> None:
    np.testing.assert_allclose(
        np.asarray(got, dtype=float).ravel(),
        np.asarray(want, dtype=float).ravel(),
        rtol=rtol,
        atol=atol,
    )


@functools.lru_cache(maxsize=None)
def model(kind: str) -> Any:
    rhs = "x1 * x2 + z + ivb + C(cat)"
    if kind == "ols":
        return sp.regress(f"yc ~ {rhs}", D)
    if kind == "logit0":  # without cat, one level of which predicts bin perfectly
        return sp.glm("bin ~ x1 * x2 + z + ivb", D, family="binomial", tol=1e-13)
    y, fam = {"logit": ("bin", "binomial"), "poisson": ("cntp", "poisson")}[kind]
    return sp.glm(f"{y} ~ {rhs}", D, family=fam, tol=1e-13)


# ----------------------------------------------------------- marginal effects
def _by_label(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values("contrast", kind="stable")


@pytest.mark.parametrize("tag", sorted(R["cmp"]))
def test_avg_comparisons_every_contrast(tag):
    kind, change = tag.split("_", 1)
    var = "x1" if change in ("iqr", "sd", "2sd", "minmax") else "cat"
    got = sp.avg_comparisons(model(kind), variables={var: change})
    want = R["cmp"][tag]
    got = got.sort_values("estimate")
    order = np.argsort(np.atleast_1d(want["est"]))
    close(got["estimate"], np.atleast_1d(want["est"])[order])
    close(got["std_error"], np.atleast_1d(want["se"])[order])


@pytest.mark.parametrize("tag", sorted(R["avg_slope"]))
def test_avg_slopes_every_scale(tag):
    kind, slope = tag.split("_")
    got = sp.avg_slopes(model(kind), variables="x1", slope=slope)
    close(got["estimate"], R["avg_slope"][tag]["est"])
    close(got["std_error"], R["avg_slope"][tag]["se"])


@pytest.mark.parametrize("tag", sorted(R["slope_by"]))
def test_comparisons_with_slope_functions_by_group(tag):
    kind, slope = tag.split("_")
    got = sp.comparisons(
        model(kind), variables="x1", comparison=f"{slope}avg", by="ivb"
    ).sort_values("ivb")
    close(got["estimate"], R["slope_by"][tag]["est"])
    close(got["std_error"], R["slope_by"][tag]["se"])


def step() -> float:
    """R divides ``exp(hi) - exp(lo)`` by ``exp(eps) eps`` with ``eps`` 1e-4 of
    the range of the variable; sp takes the limit of a step of zero."""
    return float(np.exp(1e-4 * (D["x1"].max() - D["x1"].min())))


@pytest.mark.parametrize("name", sorted(R["row"]))
def test_unit_level_comparisons(name):
    got = sp.comparisons(
        model("logit0"), variables="x1", comparison=name, newdata=D.iloc[:25]
    )
    k = step() if name == "expdydx" else 1.0
    close(got["estimate"], np.array(R["row"][name]["est"]) * k)
    # R differentiates numerically what it has already divided by a step of
    # 1e-4 of the range, which leaves rounding noise of 1e-8 in its values
    noise = 5e-8 if name == "expdydx" else 1e-9
    close(got["std_error"], np.array(R["row"][name]["se"]) * k, atol=noise)


@pytest.mark.parametrize("name", sorted(R["of_avg"]))
def test_functions_of_average_predictions(name):
    got = sp.avg_comparisons(model("logit0"), variables="x1", comparison=name)
    want = np.array(R["of_avg"][name]) * (step() if name == "expdydxavg" else 1.0)
    close(got[["estimate", "std_error"]], want)


def test_weighted_averages():
    g, w = model("logit0"), R["wts"]
    kw = dict(wts="pw")
    cols = ["estimate", "std_error"]
    for name in ("difference", "ratio"):
        r = sp.avg_comparisons(g, variables="x1", comparison=name, **kw)
        close(r[cols], w[name])
    close(sp.avg_slopes(g, variables="x1", **kw)[cols], w["slope"])
    close(sp.avg_predictions(g, **kw)[cols], w["pred"])


def test_link_scale():
    g, w = model("logit0"), R["link"]
    cols = ["estimate", "std_error"]
    close(sp.avg_comparisons(g, variables="x1", type="link")[cols], w["cmp"])
    close(sp.avg_slopes(g, variables="x1", type="link")[cols], w["slope"])
    p = sp.avg_predictions(g, by="ivb", type="link").sort_values("ivb")
    close(p[cols].to_numpy().T, w["pred"])


def test_counterfactual_values_and_cross_contrasts():
    g, cols = model("logit0"), ["estimate", "std_error"]
    p = sp.avg_predictions(g, variables={"x1": [-1, 0, 2]}).sort_values("x1")
    close(p[cols].to_numpy().T, R["pred_variables"])
    c = sp.avg_comparisons(g, variables=["x1", "ivb"], cross=True)
    close(c[cols], R["cross"])


@pytest.mark.parametrize("fun", sorted(R["grid"]))
def test_datagrid_summaries(fun):
    got = sp.datagrid(newdata=D.loc[:11, ["x1", "z"]], FUN_numeric=fun)
    assert len(got) == R["grid"][fun]["n"]
    close(sorted(got["x1"].unique()), R["grid"][fun]["x1"])


# ----------------------------------------------------------- fixest corrections
@pytest.mark.parametrize("tag", sorted(R["ssc"]))
def test_feols_small_sample_corrections(tag):
    k_fixef, k_adj, g_adj, g_df = tag.split("_")
    s = sp.ssc(k_fixef=k_fixef, k_adj=k_adj == "TRUE", G_adj=g_adj == "TRUE", G_df=g_df)
    f, want = "yc ~ x1 + x2 + z | g + cat", R["ssc"][tag]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        close(sp.feols(f, D, vcov="iid", ssc=s).std_errors, want["iid"])
        close(sp.feols(f, D, vcov="hetero", ssc=s).std_errors, want["hc"])
        close(sp.feols(f, D, vcov={"CRV1": "g"}, ssc=s).std_errors, want["cl"])
        close(sp.feols(f, D, vcov={"CRV1": "g+cat"}, ssc=s).std_errors, want["tw"])


@pytest.mark.parametrize("k_fixef", sorted(R["ssc_pois"]))
def test_fepois_small_sample_corrections(k_fixef):
    r = sp.fepois(
        "cntp ~ x1 + x2 + z | g + cat",
        D,
        vcov={"CRV1": "g"},
        ssc=sp.ssc(k_fixef=k_fixef),
    )
    close(r.std_errors, R["ssc_pois"][k_fixef])


# ----------------------------------------------------------- HonestDiD
M = json.loads((FIX / "option_gaps_effects_moments.json").read_text(encoding="utf-8"))


def _honest(tag: str, **kw: Any) -> pd.DataFrame:
    direction = tag.split("_")[-1]
    if direction in ("positive", "negative"):
        kw["bias_direction"] = direction
    if direction in ("increasing", "decreasing"):
        kw["monotonicity_direction"] = direction
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.honest_did_from_moments(
            M["b"],
            np.asarray(M["V"]),
            event_times=[-4, -3, -2, 0, 1, 2],
            grid_expand=False,
            **kw,
        )


def _limits(frame: pd.DataFrame) -> np.ndarray:
    return frame[["ci_lower", "ci_upper"]].to_numpy()


@pytest.mark.parametrize("tag", sorted(R["honest_sd"]))
def test_honest_did_smoothness_directions(tag):
    got = _honest(
        tag,
        m_grid=[0.0, 0.05],
        method="smoothness",
        honestdid_method=tag.split("_")[0],
        l_vec=[1.0, 0.0, 0.0],
    )
    close(_limits(got), R["honest_sd"][tag])


@pytest.mark.parametrize("tag", sorted(R["honest_rm"]))
def test_honest_did_relative_magnitudes(tag):
    meth, bound, _ = tag.split("_")
    got = _honest(
        tag,
        m_grid=[0.5, 1.0],
        method=(
            "relative_magnitude" if bound == "RM" else "smoothness_relative_magnitude"
        ),
        honestdid_method=meth,
        l_vec="average",
    )
    close(_limits(got), R["honest_rm"][tag])


# ----------------------------------------------------------- balance, bounds
@pytest.mark.parametrize("estimand", sorted(R["weightit"]))
def test_weightit_and_balance_table(estimand):
    """cobalt divides by the standard deviation of the weighted sample for the
    ATO and the ATM; its help page names the pooled one."""
    cov = ["x1", "x2", "z", "ivb"]
    w = sp.weightit(D, "bin", cov, method="glm", estimand=estimand)
    close(w.weights, R["weightit"][estimand])
    table = sp.bal_tab(D, "bin", cov, w, binary="std").table
    close(table["diff_adj"], R["bal"][estimand]["adj"], 1e-8)
    close(table["diff_un"], R["bal"][estimand]["un"], 1e-8)
    table = sp.bal_tab(D, "bin", cov, w, binary="std", s_d_denom="weighted").table
    close(table["diff_adj"], R["bal_weighted"][estimand]["adj"], 1e-8)
    close(table["diff_un"], R["bal_weighted"][estimand]["un"], 1e-8)


@pytest.mark.parametrize("gamma", sorted(R["sens"]))
def test_rosenbaum_statistics(gamma):
    p, w = pd.read_csv(FIX / "option_gaps_effects_pairs.csv"), R["sens"][gamma]
    for method in ("sign", "t"):
        r = sp.rosenbaum_gamma(p["t"], p["c"], method=method, gamma_grid=[float(gamma)])
        close(r.pvalue_upper, w[method], 1e-9)
