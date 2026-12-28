"""``sp.johansen(alpha=0.01)`` against Stata 18 ``vecrank, level99``.

Reference: ``_fixtures/_generate_opt27_johansen_level_Stata.py``. The critical
values are a printed table, so they are equal as printed; the statistics are
compared at the four decimals of the log (at 1e-9 in
``test_option_gaps_st_Stata_parity.py::test_johansen_trends``).
"""

import json
from pathlib import Path

import pandas as pd
import pytest

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
REF = json.loads((FX / "opt27_johansen_level_Stata.json").read_text(encoding="utf-8"))
TRENDS = {"none": "n", "rconstant": "rc", "constant": "c", "rtrend": "rt"}
TRENDS["trend"] = "ct"


@pytest.mark.parametrize("test", ["trace", "maxeig"])
@pytest.mark.parametrize("stata", list(TRENDS))
def test_one_percent_critical_values(stata, test):
    data = pd.read_csv(FX / "option_gaps_st_ts.csv")
    fit = sp.johansen(
        data, ["y1", "y2", "y3"], lags=1, trend=TRENDS[stata], test=test, alpha=0.01
    )
    statistics, critical = zip(*REF[stata][test])
    assert list(fit.critical_values) == list(critical)
    assert list(fit.test_stats) == pytest.approx(statistics, abs=5.1e-5)
    if test == "trace":  # the rank vecrank reports is that of the trace test
        assert fit.rank == REF[stata]["rank"]
