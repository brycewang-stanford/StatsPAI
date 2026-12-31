"""``sp.rkd(vce=)`` against R and Stata ``rdrobust(deriv = 1, vce = )``.

``_fixtures/_generate_rkd_vce.R`` (4.0.0 and 4.1.4) and the ``.do`` of the same
name (11.1.3 = 4.1.4) name every ``vce`` and, in the cells called ``default``,
none, on the three data sets of ``test_rkd_release_parity.py``. Tolerance 1e-6 on
bandwidths, estimates, standard errors, p-values and intervals.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
RELEASES = {"R_4.0.0": "4.0.0", "R_4.1.4": "4.1.4", "Stata_11.1.3": "4.1.4"}
REF = {
    k: pd.read_csv(FX / f"rkd_vce_{k}.csv").set_index(["data", "cell"])
    for k in RELEASES
}
DATA = {
    "small": (pd.read_csv(FX / "rkd_release_small.csv"), 0.0),
    "messy": (pd.read_csv(FX / "rkd_default_order.csv"), 0.25),
    "clean": (pd.read_csv(FX / "rd_iv_kink.csv"), 0.0),
}
VCE = ("nn", "hc0", "hc1", "hc2", "hc3")
COLUMNS = ["h", "b", "conv", "robust", "se_conv", "se_robust", "pv_conv", "pv_robust"]
COLUMNS += ["ll_conv", "ul_conv", "ll_robust", "ul_robust"]


def _numbers(data, cell, **kw):
    frame, c = DATA[data]
    design, errors, _, how = cell.split("_")
    if how == "h":
        kw["h"] = 0.6
    if design == "fuzzy":
        kw["treatment"] = "t"
    if errors == "cluster":
        kw["cluster"] = "g"
    info = sp.rkd(frame, y="y", x="x", c=c, **kw).model_info
    rows = [info["conventional"], info["robust"]]
    out = [info["bandwidth"], info["bandwidth_b"]]
    out += [r[k] for k in ("estimate", "se", "pvalue") for r in rows]
    return np.array(out + [bound for r in rows for bound in r["ci"]])


@pytest.mark.parametrize("vce", VCE)
@pytest.mark.parametrize("program", sorted(RELEASES))
@pytest.mark.parametrize("data", sorted(DATA))
def test_rkd_vce(program, data, vce):
    ref = REF[program].loc[data]
    ref = ref[ref.index.str.contains(f"_{vce}_")]
    assert len(ref) == (4 if program.startswith("Stata") else 8)
    for cell, want in ref.iterrows():
        got = _numbers(data, cell, vce=vce, rdrobust_version=RELEASES[program])
        np.testing.assert_allclose(got, want[COLUMNS], rtol=1e-6, err_msg=cell)


@pytest.mark.parametrize("program", sorted(RELEASES))
def test_nn_is_the_default_of_both_programs(program):
    """What ``sp.rkd`` will do from 2.0 when no ``vce`` is named."""
    ref = REF[program]
    cells = [i for i in ref.index if "_default_" in i[1]]
    assert len(cells) == (12 if program.startswith("Stata") else 24)
    for data, cell in cells:
        named = (data, cell.replace("_default_", "_nn_"))
        np.testing.assert_array_equal(ref.loc[(data, cell)], ref.loc[named])
        got = _numbers(data, cell, vce="nn", rdrobust_version=RELEASES[program])
        want = ref.loc[(data, cell), COLUMNS]
        np.testing.assert_allclose(got, want, rtol=1e-6, err_msg=f"{data} {cell}")
