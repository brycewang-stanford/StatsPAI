"""p-values and 95% / 90% limits of ``sp.rdrobust`` against R ``rdrobust``
4.0.0 and Stata ``rdrobust``.

``_fixtures/_generate_intervals_rd.R`` and ``.do`` run both on
``rd_weights_data.csv``. Both use the normal distribution for every ``vce``,
the cluster-robust one included, and so does ``sp.rdrobust``. The headline is
the robust row, as both print it.
"""

from __future__ import annotations

import pandas as pd
import pytest

import statspai as sp

from ._intervals import FIXTURES, check_headline, follows, load

R = load("intervals_rd_R.csv")
STATA = load("intervals_rd_Stata.csv")
SPECS = {
    "nn": {},
    "hc1": dict(vce="hc1"),
    "hc3": dict(vce="hc3"),
    "cluster": dict(vce="hc1", cluster="cl"),
    "weights": dict(weights="w"),
    "p2_covs": dict(p=2, covs=["z1"]),
    "fuzzy": dict(fuzzy="d"),
    "kink": dict(deriv=1, p=2),
    "manual": dict(h=0.4),
}


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(FIXTURES / "rd_weights_data.csv")


@pytest.mark.parametrize("spec", SPECS)
def test_rdrobust_limits(df, spec):
    fit = sp.rdrobust(df, y="y", x="x", c=0, **SPECS[spec])
    follows(fit)
    check_headline(fit, R[spec]["robust"])
    if spec != "weights":  # see the next test
        check_headline(fit, STATA[spec]["robust"])


def test_stata_drops_the_rows_of_zero_weight(df):
    """The programs differ on rows whose weight is zero (53 of 1,500 here).
    Stata removes them first, as ``if w > 0``; R, and ``sp.rdrobust``, keep
    them in the steps of the bandwidth selector that use no weights. The
    estimates were 5e-5 apart for that reason alone: on the rows with a
    positive weight every number of Stata is reproduced."""
    assert (df["w"] == 0).sum() == 53
    ref = STATA["weights"]["robust"]
    kept = sp.rdrobust(df[df["w"] > 0], y="y", x="x", c=0, weights="w")
    check_headline(kept, ref)
    everyone = sp.rdrobust(df, y="y", x="x", c=0, weights="w")
    assert 1e-5 < abs(everyone.estimate / ref["b"] - 1) < 1e-4
