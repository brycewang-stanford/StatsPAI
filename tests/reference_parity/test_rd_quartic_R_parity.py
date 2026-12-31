"""``p = 4`` with a selected bandwidth, against R rdrobust 4.1.4.

The pilot fits then reach order 6. Solved in powers of the score they lost so
many digits that the bandwidth was off by up to 6e-7 and a kink estimate by up
to 8e-6. They are solved in Legendre polynomials now.

Two of the 48 cells are still up to 1.4e-6 from R in the estimate, through a
bandwidth 1.4e-7 or less away. That is rounding in R: multiplying the score by 1,
3, 7, 0.1, 0.37, 13 or 100 moves R's own estimate by 2.6e-6 in one and by 2.3e-6
in the other. The cells are compared at R's bandwidth, and
``test_units_of_the_score`` holds ours fixed over those units.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
R = pd.read_csv(FX / "rd_quartic_R.csv")
DATA = {
    "messy": (pd.read_csv(FX / "rkd_default_order.csv"), 0.25),
    "clean": (pd.read_csv(FX / "rd_iv_kink.csv"), 0.0),
}
ROUNDED_IN_R = [
    ("messy", 0, "fuzzy", "cluster", "tri"),
    ("clean", 1, "fuzzy", "cluster", "tri"),
]
KERNEL = {"tri": "triangular", "epa": "epanechnikov", "uni": "uniform"}


@pytest.mark.parametrize("row", list(R.itertuples(index=False)), ids=lambda r: "")
def test_quartic_with_a_selected_bandwidth(row):
    frame, c = DATA[row.data]
    kw = {"fuzzy": "t"} if row.design == "fuzzy" else {}
    if row.vce == "cluster":
        kw["cluster"] = "g"
    if (row.data, row.deriv, row.design, row.vce, row.kernel) in ROUNDED_IN_R:
        kw.update(h=row.h, b=row.b)
    fit = sp.rdrobust(
        frame,
        y="y",
        x="x",
        c=c,
        deriv=row.deriv,
        p=4,
        kernel=KERNEL[row.kernel],
        vce="hc1",
        **kw,
    )
    info = fit.model_info
    h, b = np.ravel(info["bandwidth_h"])[0], np.ravel(info["bandwidth_b"])[0]
    np.testing.assert_allclose([h, b], [row.h, row.b], rtol=1e-6)
    got = [
        info["conventional"]["estimate"],
        info["robust"]["estimate"],
        info["conventional"]["se"],
        info["robust"]["se"],
    ]
    np.testing.assert_allclose(got, [row.est, row.est_bc, row.se, row.se_rb], rtol=1e-6)


@pytest.mark.parametrize("data, deriv", [("messy", 0), ("clean", 1)])
def test_units_of_the_score(data, deriv):
    frame, c = DATA[data]
    seen = []
    for unit in (1, 3, 7, 0.1, 0.37, 13, 100):
        info = sp.rdrobust(
            frame.assign(x=frame["x"] * unit),
            y="y",
            x="x",
            c=c * unit,
            deriv=deriv,
            p=4,
            fuzzy="t",
            vce="hc1",
            cluster="g",
        ).model_info
        h = np.ravel(info["bandwidth_h"])[0] / unit
        seen.append([h, info["conventional"]["estimate"]])
    seen = np.array(seen)
    np.testing.assert_allclose(seen, np.tile(seen[0], (len(seen), 1)), rtol=5e-7)
