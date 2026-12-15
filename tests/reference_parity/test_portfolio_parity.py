"""Portfolio functions against R quadprog, FRAPO and PerformanceAnalytics.

``_fixtures/_generate_portfolio_parity.R`` on ``portfolio_returns.csv`` (260
simulated periods, five assets and a benchmark). Quadratic and linear
programmes have one exact solution here, so weights agree to solver rounding.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from statspai.copulas import tail_dependence
from statspai.portfolio import performance_measures, portfolio_optimize, portfolio_risk

FIX = Path(__file__).parent / "_fixtures"


@pytest.fixture(scope="module")
def ref():
    return json.loads((FIX / "portfolio_parity.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "portfolio_returns.csv")


CASES = {
    "gmv": dict(),
    "gmv_shorts": dict(shorts=True),
    "gmv_box": dict(lower=0.1, upper=0.35),
    "efficient": dict(target_return="target"),
    "efficient_shorts": dict(target_return="target", shorts=True),
    "tangency": dict(objective="tangency", rf=1e-4),
    "max_diversification": dict(objective="max_diversification"),
    "maxdd": dict(objective="max_return", max_drawdown=0.08),
    "avedd": dict(objective="max_return", max_average_drawdown=0.03),
    "cdar": dict(objective="max_return", max_cdar=0.06),
    "mincdar": dict(objective="min_cdar"),
}


@pytest.mark.parametrize("case", list(CASES))
def test_weights(ref, data, case):
    kw = {k: ref["target"] if v == "target" else v for k, v in CASES[case].items()}
    res = portfolio_optimize(data[list("ABCDE")], **kw)
    # write_json keeps 15 significant digits of weights near one
    np.testing.assert_allclose(res.weights, ref[case], atol=1e-9)


@pytest.mark.parametrize("measure", ["var", "es"])
@pytest.mark.parametrize("method, key", [("normal", "gaussian"), ("modified",) * 2])
def test_tail_risk_contributions(ref, data, measure, method, key):
    want = ref[f"{measure}_{key}"]
    res = portfolio_risk(
        ref["w"], data[list("ABCDE")], measure=measure, method=method, ddof=1
    )
    assert res.risk == pytest.approx(want["total"], rel=1e-12)
    np.testing.assert_allclose(res.table["component"], want["contribution"], rtol=1e-11)


def test_volatility_contributions_and_ratios(ref, data):
    res = portfolio_risk(ref["w"], data[list("ABCDE")])
    np.testing.assert_allclose(res.table["component"], ref["sd_contrib"], rtol=1e-12)
    assert res.diversification_ratio == pytest.approx(ref["dr"], rel=1e-12)
    assert res.concentration_ratio == pytest.approx(ref["cr"], rel=1e-12)
    assert res.average_correlation == pytest.approx(ref["rhow"], rel=1e-12)


def test_performance_measures(ref, data):
    res = performance_measures(data["B"], data["bench"], rf=1e-4)
    for name, want in ref["perf"].items():
        # R states value at risk and expected shortfall as returns
        want = -want if name.startswith(("var_", "es_")) else want
        assert res[name] == pytest.approx(want, rel=1e-9), name


def test_tail_dependence_is_frapo(ref, data):
    X = data[list("ABCDE")]
    low = tail_dependence(X, "lower", k=30)
    np.testing.assert_allclose(low, ref["tdc_lower"], atol=1e-12)
    up = tail_dependence(X, "upper", method="stable", k=30)
    np.testing.assert_allclose(up, ref["tdc_upper_evt"], atol=1e-12)
