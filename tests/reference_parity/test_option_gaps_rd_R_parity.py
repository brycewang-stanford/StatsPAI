"""Options of the older RD functions that no comparison had used (2026-12-25).

R rdrobust 4.0.0, rdhte 0.2.0, rddensity 2.6 and rdlocrand 2.0 on
``rd_iv_hte.csv`` (``_fixtures/_generate_option_gaps_rd_R.R``): every
bandwidth rule of ``rdhte`` / ``rdbwhte``; kernel, variance, level and cutoff
of ``rdbalance``, ``rdplacebo``, ``rdsummary``, ``rdbwsensitivity`` and
``rd_robustness_table``; the binomial windows of ``rddensity``; the kernels of
``rdrandinf``.

Fits with a given bandwidth are closed form, rel 1e-9. Selected bandwidths go
through the CCT selector: rel 1e-8, and 1e-7 for the z-statistic in the far
tail of a p-value.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "option_gaps_rd_R.json").read_text(encoding="utf-8"))
D = pd.read_csv(FX / "rd_iv_hte.csv")
VCE = ["nn", "hc0", "hc1", "hc2", "hc3"]
KERNEL = {"tri": "triangular", "epa": "epanechnikov", "uni": "uniform"}


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _close(got, want, rtol=1e-8):
    np.testing.assert_allclose(
        np.asarray(got, dtype=float), np.asarray(want, dtype=float), rtol=rtol
    )


def _z(p):
    return stats.norm.isf(np.asarray(p, dtype=float) / 2)


def _row(row, ref):
    """A table row that reports the robust bias-corrected inference."""
    _close([row["estimate"], row["se"]], [ref["bc"], ref["se_rb"]])
    _close(_z(row["pvalue"]), _z(ref["p_rb"]), 1e-7)
    if "ci_lower" in row:
        _close([row["ci_lower"], row["ci_upper"]], ref["ci_rb"])


@pytest.mark.parametrize("cell", sorted(R["rdhte"]))
def test_rdhte_bandwidth_rules(cell):
    z, rule = cell.split("_")
    ref = R["rdhte"][cell]
    info = sp.rdhte(D, y="y", x="x", z=z, bwselect=rule).model_info
    _close(info["coef"], ref["coef"])
    _close(info["se_rb"], ref["se"])
    h = [v for pair in info["bandwidth_by_level"].values() for v in pair]
    _close(h, ref["h"])


@pytest.mark.parametrize("cell", sorted(R["rdbwhte"]))
def test_rdbwhte_bandwidth_rules(cell):
    z, rule = cell.split("_")
    out = sp.rdbwhte(D, y="y", x="x", z=z, bwselect=rule)
    if isinstance(out, pd.DataFrame):
        out = out[["h_left", "h_right"]].to_numpy().ravel()
    _close(np.broadcast_to(out, len(R["rdbwhte"][cell])), R["rdbwhte"][cell])


@pytest.mark.parametrize("vce", VCE)
def test_rdbalance_cutoff_and_variance(vce):
    out = sp.rdbalance(D, x="x", c=0.1, covs=["z", "zb"], vce=vce, alpha=0.1)
    for _, row in out.iterrows():
        _row(row, R["balance"][vce][row["covariate"]])
        assert row["significant"] == (row["pvalue"] < 0.1)


@pytest.mark.parametrize("vce", VCE)
def test_rdsummary_and_bandwidth_sensitivity(vce):
    kw = dict(y="y", x="x", vce=vce, alpha=0.1)
    res = sp.rdsummary(D, verbose=False, **kw)["estimate"]
    ref = R["summary"][vce]
    _close([res.estimate, res.se, *res.ci], [ref["bc"], ref["se_rb"], *ref["ci_rb"]])
    table = sp.rdbwsensitivity(D, bw_grid=[0.3, 0.5], **kw)
    for (_, row), ref in zip(table.iterrows(), R["sensitivity"][vce]):
        _row(row, ref)


def test_bandwidth_range_is_in_units_of_the_selected_bandwidth():
    h = R["summary"]["hc1"]["h"][0]
    out = sp.rdbwsensitivity(D, y="y", x="x", vce="hc1", n_grid=4, bw_range=(0.75, 1.5))
    _close(out["bandwidth"], h * np.linspace(0.75, 1.5, 4))


@pytest.mark.parametrize("vce", VCE)
@pytest.mark.parametrize("kernel", list(KERNEL))
def test_rdplacebo_kernel_variance_cutoff(kernel, vce):
    out = sp.rdplacebo(
        D,
        y="y",
        x="x",
        c=0.05,
        placebo_cutoffs=[-0.4, 0.5],
        kernel=KERNEL[kernel],
        vce=vce,
        alpha=0.1,
    )
    ref = R["placebo"][f"{kernel}_{vce}"]
    for (_, row), side in zip(out.iterrows(), ("left", "true", "right")):
        _row(row, ref[side])
    assert out["is_true_cutoff"].tolist() == [False, True, False]


def test_robustness_table_variance_and_level():
    out = sp.rd_robustness_table(D, y="y", x="x", vce="hc2", alpha=0.1)
    assert len(out) == len(R["table"])
    for _, r in out.iterrows():
        ref = R["table"][f"{r['kernel'][:3]}_{r['bwselect']}_{r['p']}"]
        conv = ["estimate_conv", "se_conv", "ci_conv_lo", "ci_conv_hi"]
        rbc = ["estimate_rbc", "se_rbc", "ci_rbc_lo", "ci_rbc_hi"]
        _close(r[conv], [ref["est"], ref["se"], *ref["ci"]])
        _close(r[rbc], [ref["bc"], ref["se_rb"], *ref["ci_rb"]])
        for side in ("h", "b"):  # one number, or a pair under msetwo
            _close(np.broadcast_to(r[side], 2), ref[side])


@pytest.mark.parametrize("n", [20, 35])
def test_rddensity_binomial_windows(n):
    out = sp.rddensity(D, x="x", bino_n=n, bino_nw=6, bino_p=0.4)
    table, ref = out.model_info["binomial_tests"], R["density"][f"n{n}"]
    _close(table["half_width"], ref["left"], 1e-12)
    assert table["n_left"].tolist() == ref["nl"]
    assert table["n_right"].tolist() == ref["nr"]
    _close(table["pvalue"], ref["p"], 1e-9)


@pytest.mark.parametrize("cell", sorted(R["randinf"]))
def test_rdrandinf_kernels(cell):
    kernel, p = cell.split("_")
    kernel = "epanechnikov" if kernel == "epan" else kernel
    # rdlocrand 2.0 takes HC2; the default follows Stata's HC3
    res = sp.rdrandinf(
        D, y="y", x="x", wl=-0.2, wr=0.2, p=int(p), kernel=kernel, vce="hc2", n_perms=20
    )
    ref = R["randinf"][cell]
    _close(res.estimate, ref["stat"], 1e-10)
    _close(_z(res.model_info["pvalue_asymptotic"]), _z(ref["p"]), 1e-9)
