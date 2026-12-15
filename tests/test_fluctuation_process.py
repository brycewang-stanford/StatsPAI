"""Fluctuation tests of sp.cusum_test: definition, size and power
(strucchange comparison in reference_parity)."""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility


def test_recursive_estimates_statistic_from_its_definition():
    """For a mean: max_k k / (sigma sqrt(n)) |mean_k - mean_n|."""
    y = np.random.default_rng(0).normal(size=50)
    n, s = len(y), np.arange(1, 51)
    path = s * np.abs(np.cumsum(y) / s - y.mean()) / (y.std(ddof=1) * np.sqrt(n))
    m = sp.cusum_test(
        pd.DataFrame({"y": y}), "y", method="recursive-estimates", rescale=False
    )
    assert m["statistic"] == pytest.approx(path.max(), rel=1e-10)


@pytest.mark.parametrize(
    "method", ["recursive-estimates", "moving-estimates", "ols-mosum"]
)
def test_size_and_power(method):
    rng = np.random.default_rng(1)
    reject = {0.0: 0, 1.5: 0}
    for _ in range(200):
        y = rng.normal(size=100)
        for jump in reject:
            d = pd.DataFrame({"y": y + jump * (np.arange(100) >= 50)})
            reject[jump] += sp.cusum_test(d, "y", method=method)["p_value"] < 0.05
    assert reject[0.0] <= 21  # 5% of 200, plus 3.6 binomial standard errors
    assert reject[1.5] >= 170


def test_refusals():
    d = pd.DataFrame({"y": np.random.default_rng(0).normal(size=40)})
    with pytest.raises(MethodIncompatibility, match="functional"):
        sp.cusum_test(d, "y", method="recursive-estimates", functional="mean")
    with pytest.raises(MethodIncompatibility, match="functional"):
        sp.cusum_test(d, "y", functional="range")
    with pytest.raises(MethodIncompatibility, match="method"):
        sp.cusum_test(d, "y", method="efp")
