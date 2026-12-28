"""``sp.rkd(rdrobust_version=)`` against the releases of R and Stata rdrobust.

``_fixtures/_generate_rkd_release.R`` (4.0.0, 4.1.1, 4.1.4) and the ``.do`` of the
same name (11.1.1 = 4.1.1, 11.1.3 = 4.1.4) run ``deriv = 1, vce = hc1`` on three
data sets: ``rkd_release_small.csv``, 400 rows on which the selected bandwidth is
sensitive to the pilot bandwidth; ``rkd_default_order.csv``, with ties, missing
values and text clusters; ``rd_iv_kink.csv``.

Tolerance 1e-6 on every number. The default follows R 4.0.0. Release 4.1.1
multiplies a pilot bandwidth by ``1 + sqrt(eps)``, which is no small change
when the plug-in formula divides by a curvature near zero: on the small sample
R's own two releases are 2e-3 apart at the default order.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
RELEASES = {
    "R_4.0.0": "4.0.0",
    "R_4.1.1": "4.1.1",
    "R_4.1.4": "4.1.4",
    "Stata_11.1.1": "4.1.1",
    "Stata_11.1.3": "4.1.4",
}
REF = {
    k: pd.read_csv(FX / f"rkd_release_{k}.csv").set_index(["data", "cell"])
    for k in RELEASES
}
DATA = {
    "small": (pd.read_csv(FX / "rkd_release_small.csv"), 0.0),
    "messy": (pd.read_csv(FX / "rkd_default_order.csv"), 0.25),
    "clean": (pd.read_csv(FX / "rd_iv_kink.csv"), 0.0),
}
HOW = {
    "auto": {},
    "p1": {"p": 1},
    "p3": {"p": 3},
    "h": {"h": 0.6},
    "uni": {"kernel": "uniform"},
    "p4h": {"p": 4, "h": 0.9},
}
ESTIMATES = ["conv", "robust", "se_conv", "se_robust", "pv_conv", "pv_robust"]
INTERVALS = ["ll_conv", "ul_conv", "ll_robust", "ul_robust"]


def _numbers(data, cell, release):
    frame, c = DATA[data]
    design, vce, how = cell.split("_")
    kw = dict(HOW[how], rdrobust_version=release)
    if design == "fuzzy":
        kw["treatment"] = "t"
    if vce == "cluster":
        kw["cluster"] = "g"
    info = sp.rkd(frame, y="y", x="x", c=c, **kw).model_info
    rows = [info["conventional"], info["robust"]]
    out = [r[k] for k in ("estimate", "se", "pvalue") for r in rows]
    return (
        np.array([info["bandwidth"], info["bandwidth_b"]]),
        np.array(out),
        np.ravel([r["ci"] for r in rows]),
    )


@pytest.mark.parametrize("program", sorted(RELEASES))
@pytest.mark.parametrize("data", sorted(DATA))
def test_rkd_is_that_release(program, data):
    ref = REF[program].loc[data]
    assert len(ref) == 24
    for cell, want in ref.iterrows():
        h, numbers, ci = _numbers(data, cell, RELEASES[program])
        np.testing.assert_allclose(h, want[["h", "b"]], rtol=1e-6, err_msg=cell)
        np.testing.assert_allclose(numbers, want[ESTIMATES], rtol=1e-6, err_msg=cell)
        np.testing.assert_allclose(ci, want[INTERVALS], rtol=1e-6, err_msg=cell)


def test_the_default_can_be_far_from_current_Stata():
    """The size the docstring states, on the reference output itself."""
    old, new = REF["R_4.0.0"], REF["Stata_11.1.1"]
    gap = (old / new - 1).abs()
    for design in ("sharp", "fuzzy"):
        cell = ("small", f"{design}_hc1_auto")
        assert 1e-3 < gap.loc[cell, "robust"] < 3e-3
    # with a bandwidth given there is no pilot, and no difference
    given = [c.endswith("_h") or c.endswith("_p4h") for _, c in gap.index]
    assert gap.loc[given].max().max() < 1e-7


def test_the_release_goes_through_the_dispatcher_and_is_recorded():
    frame, _ = DATA["small"]
    want = REF["Stata_11.1.3"].loc[("small", "fuzzy_hc1_auto")]
    fit = sp.rd(
        frame, y="y", x="x", method="kink", treatment="t", rdrobust_version="4.1.4"
    )
    np.testing.assert_allclose(
        [fit.estimate, fit.se, fit.pvalue, *fit.ci],
        want[["robust", "se_robust", "pv_robust", "ll_robust", "ul_robust"]].astype(
            float
        ),
        rtol=1e-6,
    )
    assert fit.model_info["rdrobust_version"] == "4.1.4"


def test_an_unknown_release_is_refused():
    frame, _ = DATA["small"]
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="not a release"):
        sp.rkd(frame, y="y", x="x", rdrobust_version="3.9")
