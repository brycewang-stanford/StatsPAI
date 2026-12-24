"""``sp.power_logistic`` against R WebPower 0.9.5 (``wp.logistic``).

Fixture: ``_fixtures/_generate_b7_power_logistic.R``.
"""

from pathlib import Path

import pandas as pd
import pytest

import statspai as sp

TABLE = pd.read_csv(Path(__file__).parent / "_fixtures" / "b7_power_logistic.csv")


@pytest.mark.parametrize("row", TABLE.to_dict("records"), ids=lambda r: r["family"])
def test_power_and_sample_size_match_webpower(row):
    two = pd.notna(row["par2"])
    common = {
        "p0": row["p0"],
        "p1": row["p1"],
        "alpha": row["alpha"],
        "alternative": row["alternative"],
        "family": row["family"],
        "parameter": (row["par1"], row["par2"]) if two else row["par1"],
    }
    if row["solved"] == "power":
        got = sp.power_logistic(n=row["n"], **common).power
        # WebPower integrates with R's integrate(), relative tolerance 1e-4
        # or so; the Bernoulli rows are closed form.
        tol = 1e-12 if row["family"] == "Bernoulli" else 1e-6
        assert got == pytest.approx(row["power"], rel=tol)
    else:
        got = sp.power_logistic(power=row["power"], **common)
        # its uniroot() stops at 1.2e-4 observations
        assert got.params["n_exact"] == pytest.approx(row["n"], rel=1e-6)
        assert got.power >= row["power"]
        assert sp.power_logistic(n=got.n - 1, **common).power < row["power"]
