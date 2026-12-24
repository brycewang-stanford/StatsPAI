"""``sp.drdid``: cluster-robust SEs against Stata drdid, and the three-cell
weighting against R causalweight::didweight (fixtures beside the generators).
"""

from pathlib import Path

import pandas as pd
import pytest

import statspai as sp

from ._intervals import every_fit

#: every fit below also has its p-values and limits checked
_limits = every_fit(drdid=None)

FIX = Path(__file__).parent / "_fixtures"
STATA = pd.read_csv(FIX / "drdid_cluster_Stata.csv")
CELLS = pd.read_csv(FIX / "drdid_cells_R.csv")
# Both sides solve the nuisance models iteratively; 1e-6 is the house budget
# (the largest gap seen is 5e-8, from Stata's ml tolerance).
RTOL = 1e-6

CALLS = {
    "drimp": {"est_method": "dr", "method": "imp"},
    "dripw": {"est_method": "dr", "method": "trad"},
    "reg": {"est_method": "reg"},
    "stdipw": {"est_method": "ipw"},
    "ipw": {"est_method": "ipw", "normalized": False},
}


@pytest.fixture(scope="module")
def rc():
    return pd.read_csv(FIX / "drdid_rc_cluster.csv")


@pytest.fixture(scope="module")
def panel():
    return pd.read_csv(FIX / "drdid_panel_cluster.csv")


@pytest.mark.parametrize(
    "row", list(STATA.itertuples()), ids=lambda r: "-".join(map(str, r[1:4]))
)
def test_stata_drdid_cluster(row, rc, panel):
    kwargs = dict(CALLS[row.estimator])
    if row.clustered:
        kwargs["cluster"] = "cl"
    if row.design == "rc":
        # Stata drdid carries R DRDID's sign of the pre-period regression term.
        if row.estimator == "dripw":
            kwargs["variance_convention"] = "reference"
        fit = sp.drdid(rc, "y", "d", "t", ["x1", "x2"], **kwargs)
    else:
        fit = sp.drdid(panel, "y", "d", "post", ["x"], id="id", **kwargs)
    assert fit.estimate == pytest.approx(row.att, rel=RTOL)
    assert fit.se == pytest.approx(row.se, rel=RTOL)


@pytest.mark.parametrize("trim", [0.0, 0.05, 0.1, 0.3])
def test_didweight_effect(trim, rc):
    ref = CELLS[(CELLS.what == "effect") & (CELLS.trim == trim)].value.item()
    fit = sp.drdid(
        rc, "y", "d", "t", ["x1", "x2"], est_method="ipw_cells", trim_level=1 - trim
    )
    assert fit.estimate == pytest.approx(ref, rel=RTOL)


def test_didweight_without_covariates(rc):
    ref = CELLS[CELLS.what == "effect_nox"].value.item()
    fit = sp.drdid(rc, "y", "d", "t", est_method="ipw_cells")
    assert fit.estimate == pytest.approx(ref, rel=1e-10)


@pytest.mark.parametrize("what,cluster", [("boot_se", None), ("boot_se_cluster", "cl")])
def test_didweight_bootstrap_se(what, cluster, rc):
    """The influence-function SE is near R's bootstrap SE.

    1999 draws leave a Monte Carlo error of about 1.6% in the bootstrap SE,
    and the bootstrap carries second-order terms of the three logits that a
    linearisation leaves out, so this is a 10% check, not parity.
    """
    ref = CELLS[CELLS.what == what].value.item()
    fit = sp.drdid(
        rc,
        "y",
        "d",
        "t",
        ["x1", "x2"],
        est_method="ipw_cells",
        trim_level=0.95,
        cluster=cluster,
    )
    assert fit.se == pytest.approx(ref, rel=0.10)
