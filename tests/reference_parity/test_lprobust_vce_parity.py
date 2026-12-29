"""``sp.lprobust(vce=, cluster=)`` against R and Stata ``lprobust``.

Same CSV bytes; bandwidths, estimates and both standard errors at three
points, for every variance estimator that sp.lprobust offers, with supplied
bandwidths and with the three plug-in selectors, whose pilot variances follow
``vce`` as well. ``widen=True`` against R, which widens every window to
``bwcheck`` observations; Stata does not.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

pytestmark = pytest.mark.filterwarnings("ignore")

FIX = Path(__file__).with_name("_fixtures")
POINTS = [-0.8, 0.3, 1.4]
SPECS = {
    "default": {},
    "supplied": {"h": 0.7, "b": 1.1},
    "p2d1": {"p": 2, "deriv": 1, "kernel": "triangular"},
    "imse": {"bwselect": "imse-dpi", "kernel": "uniform"},
    "ce": {"bwselect": "ce-dpi"},
}
#: (vce passed, clustered)
VARIANCES = [(v, False) for v in ("nn", "hc0", "hc1", "hc2", "hc3")]
VARIANCES += [(v, True) for v in ("nn", "hc0", "hc1", "cr1")]
COLUMNS = {"h": "h", "b": "b", "tau_us": "tau.us", "tau_bc": "tau.bc"}
COLUMNS.update({"se_us": "se.us", "se_rb": "se.rb"})


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "lprobust_vce_data.csv")


@pytest.fixture(scope="module")
def gold():
    return json.loads((FIX / "lprobust_vce_R.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("spec", SPECS)
@pytest.mark.parametrize("vce,clustered", VARIANCES)
def test_vce_and_cluster_match_r(data, gold, spec, vce, clustered):
    ref = gold[f"{spec}|{vce}|{'cluster' if clustered else 'none'}"]
    res = sp.lprobust(
        data,
        "y",
        "x",
        POINTS,
        vce=vce,
        cluster="g" if clustered else None,
        widen=True,
        **SPECS[spec],
    )
    assert res.table["N"].tolist() == ref["N"]
    for ours, theirs in COLUMNS.items():
        np.testing.assert_allclose(
            res.table[ours], ref[theirs], rtol=1e-6, err_msg=f"{spec} {vce} {ours}"
        )


@pytest.mark.parametrize("vce,clustered", VARIANCES)
def test_one_point_matches_r(data, gold, vce, clustered):
    ref = gold[f"supplied|{vce}|{'cluster' if clustered else 'none'}"]
    for i, point in enumerate(POINTS):
        fit = sp.lprobust_at_point(
            data["x"],
            data["y"],
            point,
            h=0.7,
            b=1.1,
            vce=vce,
            cluster=data["g"] if clustered else None,
        )
        assert fit.n_eff == ref["N"][i]
        ours = [getattr(fit, name) for name in COLUMNS]
        theirs = [ref[name][i] for name in COLUMNS.values()]
        np.testing.assert_allclose(ours, theirs, rtol=1e-6)


STATA_SPECS = {
    "supplied": {"h": 0.7, "b": 1.1},
    "default": {"bwselect": "imse-dpi"},
    "imse": {"bwselect": "mse-dpi", "p": 2, "deriv": 1, "kernel": "triangular"},
}


@pytest.mark.parametrize("spec", STATA_SPECS)
@pytest.mark.parametrize("vce", ["nn", "hc0", "hc1", "hc2", "hc3", "cr1"])
def test_vce_and_cluster_match_stata(data, spec, vce):
    ref = pd.read_csv(FIX / "lprobust_vce_Stata.csv").query(
        "spec == @spec and vce == @vce"
    )
    res = sp.lprobust(
        data,
        "y",
        "x",
        POINTS,
        vce=vce,
        cluster="g" if vce == "cr1" else None,
        **STATA_SPECS[spec],
    )
    assert res.table["N"].tolist() == ref["N"].tolist()
    np.testing.assert_allclose(res.table[list(COLUMNS)], ref[list(COLUMNS)], rtol=1e-6)


@pytest.mark.parametrize("vce,clustered", VARIANCES)
def test_one_point_matches_stata(data, vce, clustered):
    ref = pd.read_csv(FIX / "lprobust_vce_Stata.csv")
    key = "cr1" if clustered else vce
    ref = ref[(ref["spec"] == "supplied") & (ref["vce"] == key)]
    for point, row in zip(POINTS, ref.itertuples()):
        fit = sp.lprobust_at_point(
            data["x"],
            data["y"],
            point,
            h=0.7,
            b=1.1,
            vce=vce,
            cluster=data["g"] if clustered else None,
        )
        ours = [getattr(fit, name) for name in COLUMNS]
        theirs = [getattr(row, name) for name in COLUMNS]
        np.testing.assert_allclose(ours, theirs, rtol=1e-6)


@pytest.mark.parametrize("vce", ["hc2", "hc3", "cr2", "cr3"])
def test_block_adjusted_clustered_errors_are_refused(data, vce):
    with pytest.raises(MethodIncompatibility, match="block adjustment"):
        sp.lprobust(data, "y", "x", 0.3, h=0.7, vce=vce, cluster="g")


def test_cr1_needs_clusters_and_unknown_names_are_refused(data):
    with pytest.raises(MethodIncompatibility, match="needs cluster="):
        sp.lprobust(data, "y", "x", 0.3, h=0.7, vce="cr1")
    with pytest.raises(MethodIncompatibility, match="must be one of"):
        sp.lprobust(data, "y", "x", 0.3, h=0.7, vce="hc9")
    with pytest.raises(MethodIncompatibility, match="covgrid"):
        sp.lprobust(data, "y", "x", [0.3, 0.5], h=0.7, vce="hc1", covgrid=True)


def test_a_row_without_a_cluster_is_dropped(data):
    holed = data.assign(g=data["g"].where(data.index % 10 != 0))
    a = sp.lprobust(holed, "y", "x", 0.3, h=0.7, cluster="g").table
    b = sp.lprobust(holed.dropna(), "y", "x", 0.3, h=0.7, cluster="g").table
    pd.testing.assert_frame_equal(a, b)


def test_clusters_of_one_row_give_hc0_up_to_the_factor(data):
    alone = data.assign(g=np.arange(len(data)))
    a = sp.lprobust(alone, "y", "x", 0.3, h=0.7, cluster="g").table.iloc[0]
    b = sp.lprobust(alone, "y", "x", 0.3, h=0.7, vce="hc0").table.iloc[0]
    n = a["N"]  # (n-1)/(n-k) * n/(n-1) with k = 2 and 3
    assert a["se_us"] / b["se_us"] == pytest.approx(np.sqrt(n / (n - 2)), rel=1e-12)
    assert a["se_rb"] / b["se_rb"] == pytest.approx(np.sqrt(n / (n - 3)), rel=1e-12)
