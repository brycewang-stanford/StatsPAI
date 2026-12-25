"""``sp.qvf`` and ``sp.rcal`` with ``family='nbreg'`` (``nb_alpha=``) and with
an error variance known from outside the sample (``error_cov=``).

Reference: the stacked estimating equations in Stata 18 ``gmm``
(``_fixtures/_generate_option_values_calibration_Stata.do``), on the data of
``test_mismeasured_stata_parity.py``, which has the other families.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = pathlib.Path(__file__).parent / "_fixtures"
REF = pd.read_csv(
    _FIX / "option_values_calibration_Stata.csv",
    encoding="utf-8",
    skipinitialspace=True,
).set_index(["key", "coef"])


@pytest.mark.parametrize("key", list(dict.fromkeys(REF.index.get_level_values(0))))
def test_stacked_equations(key: str) -> None:
    command, model = key.split("_")[:2]
    clustered = key.endswith("_cluster")
    d = pd.read_csv(_FIX / "mismeasured.csv", encoding="utf-8")
    options = {"cluster": "g"} if clustered else {}
    if model.startswith("nbreg"):
        options["family"] = "nbreg"
        options["nb_alpha"] = {"nbreg1": 1.0, "nbreg04": 0.4}[model]
    else:
        options["family"] = model
    y = "lin" if model == "gaussian" else "count"
    if command == "qvf":
        x = "w1"
        fit = sp.qvf(f"{y} ~ w1 + z", d, endog=x, instruments=["w2", "v"], **options)
    else:
        x = "xt"
        if command == "rcalknown":
            options["error_cov"] = 0.2
        fit = sp.rcal(
            f"{y} ~ xt + z", d, measurements={x: ["w1", "w2", "w3"]}, **options
        )
    # gmm has no G / (G - 1) with clusters; ours, like glm, has it
    G = d["g"].nunique()
    factor = np.sqrt(G / (G - 1)) if clustered else 1.0
    for theirs, ours in (("bx", x), ("bz", "z"), ("b0", fit.params.index[0])):
        want = REF.loc[(key, theirs)]
        se = factor * want["se"]
        assert abs(fit.params[ours] - want["b"]) < 1e-7 * se
        # gmm differentiates its moments numerically
        assert fit.std_errors[ours] == pytest.approx(se, rel=1e-6)
