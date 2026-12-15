"""``sp.ordinal_gof`` against R generalhoslem 1.3.4.

Fixture: ``_fixtures/_generate_b7_ordinal_gof.R`` (``logitgof(ord = TRUE)``,
``lipsitz.test``, ``pulkrob.chisq``, ``pulkrob.deviance`` after
``ordinal::clm``).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
TABLE = pd.read_csv(FIX / "b7_ordinal_gof.csv").query("model != 'version'")


@pytest.fixture(scope="module")
def fits():
    d = pd.read_csv(FIX / "b7_discrete.csv")
    d["c3"] = d["g"] % 3
    return d, {
        "logit": sp.ologit("o ~ x1 + x2 + b", data=d),
        "factor": sp.ologit("o ~ x1 + x2 + b + C(c3)", data=d),
        "cloglog": sp.ordinal_model("o ~ x1 + x2 + b", data=d, link="cloglog"),
    }


@pytest.mark.filterwarnings("ignore:ordinal_gof")
@pytest.mark.parametrize("row", TABLE.to_dict("records"), ids=lambda r: r["test"])
def test_statistics_match_generalhoslem(fits, row):
    data, models = fits
    factor = row["model"] == "factor"
    out = sp.ordinal_gof(
        models[row["model"]],
        row["test"],
        categorical=["b", "c3"] if factor else "b",
        data=data,
        groups=int(row["groups"]) or 10,
        # R subtracts the number of variables, here 2, not the 3 indicators
        n_terms=2 if factor else None,
    )[row["test"]]
    assert out["df"] == int(row["df"])
    # both maximise the likelihood to a gradient of about 1e-11
    np.testing.assert_allclose(out["statistic"], float(row["statistic"]), rtol=1e-8)
    np.testing.assert_allclose(out["pvalue"], float(row["pvalue"]), rtol=1e-8)
