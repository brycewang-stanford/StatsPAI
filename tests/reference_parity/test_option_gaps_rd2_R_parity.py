"""Options of the RD functions that no comparison had used, second part.

Bandwidth rules and kernels of ``rdbwselect``, ``rd2d_bw``, ``rd_honest`` and
``lprobust``, kernels of the kink design, the rank and Kolmogorov-Smirnov
statistics of ``rdrandinf`` and the windows of ``rddensity``, each against the R
package on the same rows (``_fixtures/_generate_option_gaps_rd2_R.R``).
"""

from __future__ import annotations

import json
import pathlib
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = pathlib.Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "option_gaps_rd2_R.json").read_text(encoding="utf-8"))
TWO = json.loads((FIX / "rdhonest_two_optima_R.json").read_text(encoding="utf-8"))
DATA = pd.read_csv(FIX / "rd_iv_hte.csv")
KINK = pd.read_csv(FIX / "rd_iv_kink.csv")
PLANE = pd.read_csv(FIX / "rd_open_bd.csv")
KERNEL = {"tri": "triangular", "epa": "epanechnikov", "uni": "uniform"}
KERNEL["gau"] = "gaussian"


def close(got: Any, want: Any, rtol: float = 1e-8, **kw: Any) -> None:
    np.testing.assert_allclose(
        np.asarray(got, dtype=float), np.asarray(want, dtype=float), rtol=rtol, **kw
    )


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


@pytest.mark.parametrize("cell", sorted(R["bw"]))
def test_rdbwselect_rule_and_kernel(cell):
    kernel, rule = cell.split("_")
    kw = dict(y="y", x="x", kernel=kernel, bwselect=rule)
    names = ["h_left", "h_right", "b_left", "b_right"]
    close(sp.rdbwselect(DATA, **kw)[names].iloc[0], R["bw"][cell])
    more = dict(c=0.1, p=2, vce="hc1", masspoints="off")
    close(sp.rdbwselect(DATA, **kw, **more)[names].iloc[0], R["bw2"][cell])


@pytest.mark.parametrize("auto", [False, True])
@pytest.mark.parametrize("cell", sorted(R["kink"]))
def test_rkd_kernel_and_order(cell, auto):
    kernel, p = cell.split("_")
    ref = R["kink_auto" if auto else "kink"][cell]
    kw = {} if auto else {"h": 0.5}
    res = sp.rkd(
        KINK, y="y", x="x", kernel=kernel, p=int(p), alpha=0.1, vce="hc1", **kw
    )
    for i, part in ((0, "conventional"), (2, "robust")):
        got = res.model_info[part]
        close(got["estimate"], ref["coef"][i])
        close(got["se"], ref["se"][i])
        close(got["ci"], ref["ci"][2 * i : 2 * i + 2])


BW2D = {
    **{("rd2d_rule", r): {"bwselect": r} for r in R["rd2d_rule"]},
    **{("rd2d_vce", v): {"vce": v} for v in R["rd2d_vce"]},
    **{("rd2d_mass", m): {"masspoints": m} for m in R["rd2d_mass"]},
    ("rd2d_p2", ""): {"p": 2},
    ("rd2d_deriv", ""): {"p": 2, "deriv": (1, 0)},
    ("rd2d_scale", ""): {"scaleregul": 0, "scalebiascrct": 0.5},
}
for _k in R["rd2d_kernel"]:
    _kernel, _method = _k.split("_")
    BW2D["rd2d_kernel", _k] = {"kernel": KERNEL[_kernel], "method": _method}


@pytest.mark.parametrize("cell", sorted(BW2D), ids="-".join)
def test_rd2d_bandwidths(cell):
    group, name = cell
    ref = R[group][name] if name else R[group]
    points = np.column_stack([ref["b1"], ref["b2"]])
    got = sp.rd2d_bw(
        PLANE,
        y="y",
        x1="x1",
        x2="x2",
        treatment="t",
        eval_points=points,
        **BW2D[cell],
    )
    for h in ("h01", "h02", "h11", "h12"):
        close(got[h], ref[h], err_msg=h)


@pytest.mark.parametrize("approach", ["location", "distance"])
@pytest.mark.parametrize("cell", sorted(R["cap_location"]))
def test_rd2d_bandwidth_stays_inside_the_data(cell, approach):
    """Without the cap, up to 45% too wide on these outcomes."""
    i, rule = cell.split("_")
    ref = R[f"cap_{approach}"][cell]
    got = sp.rd2d_bw(
        PLANE.assign(y=R["cap_y"][int(i) - 1]),
        y="y",
        x1="x1",
        x2="x2",
        treatment="t",
        approach=approach,
        eval_points=np.column_stack([ref["b1"], ref["b2"]]),
        bwselect=rule,
        scaleregul=0,
    )
    for h in set(ref) - {"b1", "b2"}:
        close(got[h], ref[h], err_msg=h)


@pytest.mark.parametrize("cell", sorted(R["honest"]))
def test_rd_honest_kernel_criterion_class(cell):
    kernel, criterion, sclass = cell.split("_")
    ref = R["honest"][cell]
    res = sp.rd_honest(
        DATA,
        y="y",
        x="x",
        M=2.0,
        kernel=kernel,
        opt_criterion=criterion.lower(),
        sclass=sclass,
        alpha=0.1,
    )
    # In one cell two bandwidths are equally good to 1.5e-6, and R gives either
    # when the data change in the last digit, about half the time each.
    answers = TWO[cell] if cell in TWO else [ref]
    ref = min(answers, key=lambda r: abs(r["estimate"] - res.estimate))
    close(
        [res.estimate, res.se, *res.ci],
        [ref["estimate"], ref["std.error"], ref["conf.low"], ref["conf.high"]],
        rtol=1e-6,
    )


def test_rd_honest_two_equal_bandwidths():
    """R's own two answers, each reproduced at its bandwidth."""
    assert list(TWO) == ["triangular_MSE_T"] and len(TWO["triangular_MSE_T"]) == 2
    for ref in TWO["triangular_MSE_T"]:
        res = sp.rd_honest(
            DATA, y="y", x="x", M=2.0, h=ref["bandwidth"], sclass="T", alpha=0.1
        )
        close(
            [res.estimate, res.se, *res.ci],
            [ref["estimate"], ref["std.error"], ref["conf.low"], ref["conf.high"]],
            rtol=1e-8,
        )


@pytest.mark.parametrize("cell", sorted(R["randinf"]))
def test_rdrandinf_statistics(cell):
    statistic, w = cell.split("_")
    res = sp.rdrandinf(
        DATA, y="y", x="x", wl=-float(w), wr=float(w), statistic=statistic, n_perms=20
    )
    got = res.model_info["results_by_stat"][statistic]
    close(got["observed_stat"], R["randinf"][cell]["stat"])
    close(got["pvalue_asymptotic"], R["randinf"][cell]["p"])


def test_rdrandinf_all_statistics_at_once():
    res = sp.rdrandinf(DATA, y="y", x="x", wl=-0.2, wr=0.2, statistic="all", n_perms=20)
    got = res.model_info["results_by_stat"]
    names = ["diffmeans", "ksmirnov", "ranksum"]
    close([got[k]["observed_stat"] for k in names], R["randinf_all"]["stat"])
    close([got[k]["pvalue_asymptotic"] for k in names], R["randinf_all"]["p"])


@pytest.mark.parametrize("n", sorted(R["binoN"]))
def test_rddensity_first_window(n):
    ref = R["binoN"][n]
    res = sp.rddensity(DATA, x="x", bino_n=int(n))
    got = res.model_info["binomial_tests"]
    close(got["half_width"], ref["left"])
    assert got["n_left"].tolist() == ref["n_left"]
    assert got["n_right"].tolist() == ref["n_right"]
    close(got["pvalue"], ref["p"])


@pytest.mark.parametrize("cell", sorted(R["lprobust"]))
def test_lprobust_rule_and_kernel(cell):
    kernel, rule = cell.split("_")
    ref = pd.DataFrame(R["lprobust"][cell])
    res = sp.lprobust(
        DATA,
        y="y",
        x="x",
        eval_points=[-0.5, 0.0, 0.5],
        kernel=KERNEL[kernel],
        bwselect=rule,
    )
    close(res.table["N"], ref["N"])
    for ours, theirs in (("h", "h"), ("b", "b"), ("tau_us", "tau.us")):
        close(res.table[ours], ref[theirs], err_msg=ours)
    for ours, theirs in (
        ("tau_bc", "tau.bc"),
        ("se_us", "se.us"),
        ("se_rb", "se.rb"),
    ):
        close(res.table[ours], ref[theirs], err_msg=ours)
