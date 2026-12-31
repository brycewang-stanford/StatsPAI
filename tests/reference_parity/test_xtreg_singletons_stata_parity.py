"""``xtreg, fe`` through ``sp.stata`` when some panels have one observation.

A unit seen once does not move the slopes, but Stata keeps it: it counts in N
and in the clusters. ``sp.feols`` drops such units by default, so through
1.69.0 the clustered standard errors of the translation were up to 0.2% off on
these data. Reference numbers: ``_fixtures/_generate_xtreg_singletons.do``.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
DATA = pd.read_csv(_FIX / "xtreg_singletons_data.csv")
REF = pd.read_csv(_FIX / "xtreg_singletons_Stata.csv", keep_default_na=False)


@pytest.mark.parametrize("row", REF.to_dict("records"), ids=lambda r: r["vce"][4:])
def test_a_panel_seen_once_stays_in_the_sample(row: dict) -> None:
    line = f"xtreg y x z {row['weight']}, fe {row['vce']}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.stata(f"xtset id t\n{line}", data=DATA)
    names = ["x", "z"]
    np.testing.assert_allclose(fit.params[names], [row["b_x"], row["b_z"]], rtol=1e-9)
    np.testing.assert_allclose(
        fit.std_errors[names], [row["se_x"], row["se_z"]], rtol=1e-9
    )
    assert fit.nobs == row["n"] == len(DATA)


def test_dropping_them_changes_the_clustered_errors() -> None:
    """The default of ``sp.feols`` (as fixest and reghdfe) is another number."""
    once = DATA.groupby("id")["t"].transform("size") == 1
    assert once.sum() == 10
    kept, dropped = (
        sp.feols("y ~ x + z | id", DATA, cluster="id", fixef_rm=how)
        for how in ("none", "singleton")
    )
    np.testing.assert_allclose(dropped.params, kept.params, rtol=1e-9)
    # G/(G - 1) and (N - 1)/(N - K) with 50 clusters and 180 rows, not 60, 190
    ratio = (50 / 49 * 179 / 177) / (60 / 59 * 189 / 187)
    np.testing.assert_allclose(
        (dropped.std_errors / kept.std_errors) ** 2, ratio, rtol=1e-9
    )
