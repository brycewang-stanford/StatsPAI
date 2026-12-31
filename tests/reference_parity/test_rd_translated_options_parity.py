"""``sp.stata("rdrobust ...")`` with ``scaleregul()``, ``vce(nn #)`` and
``vce(nncluster ...)`` vs Stata 18 (rdrobust 11.1.1), and the same for
``rdbwselect``.

These options used to be reported as not translated although ``sp.rdrobust``
and ``sp.rdbwselect`` have them. In the current Stata command ``vce(nncluster
g #)`` gives the numbers of ``vce(cluster g)``, so both become ``cluster=``.
Data-driven bandwidths agree to 7e-8, a fixed bandwidth to 3e-14.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
_LINES = [
    line.split("|")
    for line in (_FIX / "rd_translated_options_Stata.txt")
    .read_text(encoding="utf-8")
    .splitlines()[1:]
]


def _run(command):
    data = pd.read_csv(_FIX / "rd_translated_options_data.csv")
    assert sp.from_stata(command)["untranslated_options"] == []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.stata(command, data=data)


@pytest.mark.parametrize("line", [v for v in _LINES if not v[0].startswith("BW")])
def test_rdrobust(line):
    fit = _run(f"rdrobust y x, {line[0]}")
    info = fit.model_info
    table = info["conventional"], info["robust"]
    h, b = (np.ravel(info[k])[0] for k in ("bandwidth_h", "bandwidth_b"))
    got = [h, b, table[0]["estimate"], table[1]["estimate"]]
    got += [table[0]["se"], table[1]["se"]]
    np.testing.assert_allclose(got, np.array(line[1:], float), rtol=1e-6)


@pytest.mark.parametrize("line", [v for v in _LINES if v[0].startswith("BW")])
def test_rdbwselect(line):
    row = _run(f"rdbwselect y x, {line[0][3:]}").iloc[0]
    for entry in line[1:]:
        name, value = entry.split("=")
        side = "right" if name.endswith("_r") else "left"
        assert row[f"{name[0]}_{side}"] == pytest.approx(float(value), rel=1e-6)
