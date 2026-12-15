"""sp.ltsreg against R robustbase::ltsReg and the fluctuation tests of
sp.cusum_test against strucchange."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
LTS = json.loads((FIX / "lts_robustbase.json").read_text(encoding="utf-8"))["sets"]
EFP = json.loads((FIX / "efp_strucchange.json").read_text(encoding="utf-8"))


def _rel(a, b, tol):
    np.testing.assert_allclose(np.asarray(a, float), np.asarray(b, float), rtol=tol)


@pytest.mark.parametrize(
    "name, coverage",
    [
        ("stackloss", 0.5),
        ("stackloss", 0.75),
        ("starsCYG", 0.5),
        ("starsCYG", 0.75),
        ("syn", 0.75),
    ],
)
def test_lts_equals_robustbase(name, coverage):
    """Without the finite-sample factors. The data sets have 21, 47 and 120
    rows; R's search is exhaustive on the first two."""
    d, f = pd.DataFrame(LTS[name]["data"]), LTS[name]["formula"]
    ref = next(
        q for q in LTS[name]["fits"] if q["alpha"] == coverage and not q["correction"]
    )
    m = sp.ltsreg(f, d, coverage=coverage, small_sample=False)
    info = m.model_info
    assert info["h"] == ref["h"]
    _rel(info["raw_coefficients"], ref["raw"], 1e-9)
    _rel(info["raw_scale"], ref["raw_scale"], 1e-9)
    assert (info["weights"].to_numpy() == np.array(ref["raw_weights"])).all()
    _rel(m.params, ref["coef"], 1e-9)
    _rel(info["scale"], ref["scale"], 1e-9)
    if (name, coverage) != ("stackloss", 0.5):
        _rel(m.std_errors, ref["se"], 1e-9)


def test_stackloss_standard_errors_are_those_of_the_weights_reported():
    """R's summary() at alpha = .5 uses a second set of weights, derived from
    the reweighted scale, for its covariance. Ours is the regression on the
    rows kept."""
    d = pd.DataFrame(LTS["stackloss"]["data"])
    m = sp.ltsreg("loss ~ air + water + acid", d, coverage=0.5, small_sample=False)
    keep = m.model_info["weights"].to_numpy() == 1
    ols = sp.regress("loss ~ air + water + acid", data=d[keep])
    _rel(m.params, ols.params[m.params.index], 1e-9)
    ratio = (m.std_errors / ols.std_errors[m.params.index]).to_numpy()
    _rel(ratio, np.full(4, ratio[0]), 1e-9)


def test_lts_objective_is_never_above_the_references():
    """Both references search at random on the 120 rows; a lower sum of
    squares is a better solution of the same problem."""
    d = pd.DataFrame(LTS["syn"]["data"])
    y, X = d["y"].to_numpy(), np.column_stack([np.ones(len(d)), d[["x1", "x2"]]])
    ref = next(q for q in LTS["syn"]["fits"] if q["alpha"] == 0.5)

    def objective(b, h):
        return float(np.sort((y - X @ np.asarray(b)) ** 2)[:h].sum())

    m = sp.ltsreg("y ~ x1 + x2", d, coverage=0.5, small_sample=False)
    ours = objective(m.model_info["raw_coefficients"], ref["h"])
    assert ours <= objective(ref["raw"], ref["h"]) * (1 + 1e-12)
    for name, v in LTS.items():
        d = pd.DataFrame(v["data"])
        lhs, rhs = (s.strip() for s in v["formula"].split("~"))
        y = d[lhs].to_numpy(float)
        X = np.column_stack([np.ones(len(d)), d[[s.strip() for s in rhs.split("+")]]])
        h = len(d) // 2 + (X.shape[1] + 1) // 2
        m = sp.ltsreg(v["formula"], d, h=h, small_sample=False)
        ours = objective(m.model_info["raw_coefficients"], h)
        assert ours <= objective(v["lqs"]["coef"], h) * (1 + 1e-12), name


@pytest.mark.parametrize("name", ["stackloss", "starsCYG"])
def test_small_sample_factor_is_near_robustbase(name):
    """robustbase reads its factor from a formula fitted to simulations; ours
    is simulated for the sample at hand. Same quantity, not the same number:
    within 7 per cent."""
    v = LTS[name]
    ref = next(q for q in v["fits"] if q["alpha"] == 0.5 and q["correction"])
    m = sp.ltsreg(v["formula"], pd.DataFrame(v["data"]), coverage=0.5)
    _rel(m.model_info["correction_raw"], ref["raw_cnp2"][1], 0.07)


METHOD = {
    "RE": "recursive-estimates",
    "ME": "moving-estimates",
    "OLS-MOSUM": "ols-mosum",
}


@pytest.mark.parametrize("i", range(len(EFP["runs"])))
def test_fluctuation_tests_equal_strucchange(i):
    r = EFP["runs"][i]
    if r["set"] == "d":
        d, y, x = pd.DataFrame(EFP["data"]), "y", ["x1", "x2"]
    else:
        d, y, x = pd.DataFrame({"nile": EFP["nile"]}), "nile", None
    m = sp.cusum_test(
        d,
        y,
        x,
        method=METHOD[r["type"]],
        bandwidth=r["h"],
        rescale=r["rescale"],
        functional=r["functional"],
    )
    assert m["statistic"] == pytest.approx(r["stat"], rel=1e-9)
    if r["type"] == "RE":
        # closed-form law (the sup or the range of a Brownian bridge)
        assert m["p_value"] == pytest.approx(r["p"], rel=1e-9, abs=1e-12)
    elif 0.01 < r["p"] < 0.2:
        # strucchange interpolates a table of simulated critical values
        assert m["p_value"] == pytest.approx(r["p"], abs=0.01)
    elif r["p"] <= 0.01:  # the end of that table
        assert m["p_value"] <= 0.0105
