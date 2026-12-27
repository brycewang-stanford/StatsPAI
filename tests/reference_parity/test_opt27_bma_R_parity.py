"""``sp.bma``: the probit link against ``BMA::bic.glm``, and the options that
only name what the default already does.

Reference: ``_fixtures/_generate_opt27_bma.R`` on the data of
``test_bayes_mcmc_parity.py``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import NumericalInstability

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "opt27_bma_R.json").read_text(encoding="utf-8"))
XN = [f"x{i}" for i in range(1, 10)]
RHS = " + ".join(XN)


@pytest.fixture(scope="module")
def d():
    return pd.read_csv(FX / "bayes_bma.csv")


def test_probit_models_in_occams_window(d):
    out = sp.bma(f"yb ~ {RHS}", d, family="binomial", link="probit")
    ref = R["probit"]
    which = [" ".join(x for x in XN if m[x]) for _, m in out.models.iterrows()]
    assert which == ref["which"]
    np.testing.assert_allclose(out.models["post_prob"], ref["postprob"], rtol=1e-8)
    np.testing.assert_allclose(out.models["deviance"], ref["deviance"], rtol=1e-9)


def test_probit_average_over_every_model(d):
    """All 512 models by ``glm.fit`` converged to 1e-14; ``bic.glm`` keeps the
    coefficients of ``glm()`` at its default tolerance, about five digits."""
    out = sp.bma(f"yb ~ {RHS}", d, family="binomial", link="probit", occam_ratio=np.inf)
    ref, t = R["probit_all"], out.table.loc[["Intercept"] + XN]
    assert out.n_models == 512
    np.testing.assert_allclose(t["pip"].iloc[1:], ref["pip"], rtol=1e-7)
    np.testing.assert_allclose(t["post_mean"], ref["mean"], rtol=1e-7)
    np.testing.assert_allclose(t["post_sd"], ref["sd"], rtol=1e-7)


@pytest.mark.parametrize(
    "y, family, link",
    [
        ("y", "gaussian", "identity"),
        ("yb", "binomial", "logit"),
        ("yg", "gamma", "inverse"),
    ],
)
def test_naming_the_default_link(d, y, family, link):
    a = sp.bma(f"{y} ~ {RHS}", d, family=family)
    b = sp.bma(f"{y} ~ {RHS}", d, family=family, link=link)
    pd.testing.assert_frame_equal(a.table, b.table)


def test_enumeration_is_the_default_up_to_twenty_terms(d):
    a = sp.bma(f"y ~ {RHS}", d, method="gprior")
    b = sp.bma(f"y ~ {RHS}", d, method="gprior", search="enumerate")
    assert a.settings["search"] == "enumerate" and b.n_models == 512
    pd.testing.assert_frame_equal(a.table, b.table)


def test_the_search_budget_stops_and_never_truncates(d):
    a = sp.bma(f"y ~ {RHS}", d)
    b = sp.bma(f"y ~ {RHS}", d, max_nodes=2_000)
    pd.testing.assert_frame_equal(a.table, b.table)
    with pytest.raises(NumericalInstability, match="more than 3 nodes"):
        sp.bma(f"y ~ {RHS}", d, max_nodes=3)
