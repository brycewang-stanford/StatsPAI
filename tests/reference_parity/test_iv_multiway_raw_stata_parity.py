"""Two-way clustered IV variances that are not positive semi-definite.

``reghdfe`` sets negative eigenvalues to zero; ``ivreghdfe`` and ``ivreg2`` do
not, and post negative variances, which print as missing standard errors.
``sp.iv`` repairs by default and gives the numbers of Stata with
``psd_correct=False``, with ``absorb=`` as without it.

Reference numbers: ``_fixtures/_generate_iv_multiway_raw.do``.
"""

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
DATA = pd.read_csv(_FIX / "multiway_translation_data.csv").assign(
    iv=lambda d: d.x + (d.id * 7 + d.t * 3) % 11 / 5,
    iv2=lambda d: d.z * d.x + (d.id * 3 + d.t) % 7,
)
REF = pd.read_csv(_FIX / "iv_multiway_raw_Stata.csv")


def _fit(case: str, psd_correct: bool) -> Any:
    command, names = case.split(":")
    instruments = "iv + iv2" if command == "ivreghdfe_over" else "iv"
    absorb = {} if command == "ivreg2" else {"absorb": "region"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.iv(
            f"y ~ (x ~ {instruments}) + z",
            DATA,
            cluster=names.split("_"),
            psd_correct=psd_correct,
            **absorb,
        )


@pytest.mark.parametrize("case", REF["case"].unique())
def test_without_the_repair_the_variance_is_that_of_stata(case: str) -> None:
    ref = REF[REF["case"] == case].set_index("term")
    fit = _fit(case, psd_correct=False)
    np.testing.assert_allclose(fit.params[ref.index], ref["b"], rtol=1e-10)
    # a negative variance has no standard error in either program
    stata = np.sqrt(ref["variance"].where(ref["variance"] > 0))
    np.testing.assert_allclose(fit.std_errors[ref.index], stata, rtol=1e-10)


def test_the_default_gives_every_coefficient_a_standard_error() -> None:
    negative = REF.loc[REF["variance"] < 0, "case"].unique()
    assert len(negative) >= 9
    for case in negative:
        assert (_fit(case, psd_correct=True).std_errors[["x", "z"]] > 0).all()
