"""Row weights on an unbalanced panel: ``sp.callaway_santanna`` vs Stata csdid.

The panel has a weight that changes over time and is missing in 12% of the
rows. ``csdid y [iw=w], method(reg)`` (csdid 1.81, Stata 18) was run as a
black box; every ATT(g, t), every ``estat`` aggregate and their standard
errors are in ``_fixtures/cs_row_weights_unbal_Stata.csv``.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

FIX = Path(__file__).parent / "_fixtures"
DATA = pd.read_csv(FIX / "cs_row_weights_unbal.csv")
STATA = pd.read_csv(FIX / "cs_row_weights_unbal_Stata.csv")

# Closed-form weighted means on both sides, data read from the same bytes.
RTOL = 1e-10


def _fit(data=DATA, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.callaway_santanna(
            data,
            y="y",
            g="g",
            t="year",
            i="id",
            weights="w",
            estimator="reg",
            weights_period=kw.pop("weights_period", "earlier"),
            **kw,
        )


def _check(got, ref):
    np.testing.assert_allclose(
        np.asarray(got, float), np.asarray(ref, float), rtol=RTOL
    )


def _cells(spec):
    ref = STATA[(STATA.spec == spec) & (STATA.block == "attgt")].copy()
    part = ref["name"].str.extract(r"g(\d+):t_(\d+)_(\d+)").astype(int)
    ref["group"] = part[0]
    # csdid writes the pair in time order: the cell's period is the second,
    # or the first when the second is the (later) universal base period
    long2_lead = (spec == "long2") & (part[2] == part[0] - 1)
    ref["time"] = np.where(long2_lead, part[1], part[2])
    return ref


@pytest.mark.parametrize("spec", ["never", "notyet"])
def test_csdid_row_weights_on_an_unbalanced_panel(spec):
    control = "nevertreated" if spec == "never" else "notyettreated"
    fit = _fit(parity="stata", control_group=control)
    ref = _cells(spec)
    got = fit.detail.merge(ref, on=["group", "time"], suffixes=("", "_s"))
    assert len(got) == len(ref) == len(fit.detail)
    _check(got["att"], got["b"])
    _check(got["se"], got["se_s"])
    overall = {
        "simple": "ATT",
        "group": "GAverage",
        "calendar": "CAverage",
        "event": "Post_avg",
    }
    for block, name in overall.items():
        agg = sp.aggte(fit, type="dynamic" if block == "event" else block)
        rows = STATA[(STATA.spec == spec) & (STATA.block == block)]
        head = rows[rows.name == name].iloc[0]
        _check([agg.estimate, agg.se], [head.b, head.se])
        cells = rows[~rows.name.isin([name, "Pre_avg"])]
        if block != "simple":
            _check(agg.detail["att"], cells["b"])
            _check(agg.detail["se"], cells["se"])
        if block == "event":
            pre = agg.model_info["pre_average"]
            row = rows[rows.name == "Pre_avg"].iloc[0]
            _check([pre["estimate"], pre["se"]], [row.b, row.se])


def test_csdid_long2_uses_the_earlier_row_and_base_does_not():
    """``long2``: the base period of a lead is the later row."""
    ref = _cells("long2").set_index(["group", "time"])
    early = _fit(base_period="universal").detail.set_index(["group", "time"])
    base = _fit(base_period="universal", weights_period="base")
    base = base.detail.set_index(["group", "time"])
    _check(early["att"], ref.loc[early.index, "b"])
    _check(early["se"], ref.loc[early.index, "se"])
    post = early["relative_time"] >= 0
    _check(base.loc[post, "att"], ref.loc[early.index[post], "b"])
    # one lead by hand, with the weight of the base period 2002
    wide = DATA.dropna().pivot(index="id", columns="year", values=["y", "w"])
    g = DATA.groupby("id")["g"].first()
    dy = wide["y"][2000] - wide["y"][2002]
    w = wide["w"][2002]
    seen = dy.notna()
    by_hand = np.average(
        dy[seen & (g == 2003)], weights=w[seen & (g == 2003)]
    ) - np.average(dy[seen & (g == 0)], weights=w[seen & (g == 0)])
    _check([base.loc[(2003, 2000), "att"]], [by_hand])


def test_rows_without_a_weight_leave_the_sample_with_a_warning():
    with pytest.warns(UserWarning, match="dropped"):
        a = sp.callaway_santanna(
            DATA, "y", "g", "year", "id", weights="w", weights_period="earlier"
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b = sp.callaway_santanna(
            DATA.dropna(subset=["w"]),
            "y",
            "g",
            "year",
            "id",
            weights="w",
            weights_period="earlier",
        )
    assert a.estimate == b.estimate and a.se == b.se


def test_row_weight_refusals():
    with pytest.raises(MethodIncompatibility, match="within-unit differences"):
        _fit(balance="none")
    with pytest.raises(MethodIncompatibility, match="negative"):
        _fit(DATA.assign(w=-DATA["w"]))
    zero = DATA.assign(w=DATA["w"].where(DATA["year"] != 2001, 0.0))
    with pytest.raises(MethodIncompatibility, match="sums to zero"):
        _fit(zero)
    with pytest.raises(MethodIncompatibility, match="must be one of"):
        _fit(weights_period="first")
