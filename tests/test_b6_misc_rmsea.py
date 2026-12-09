"""RMSEA divisor of sp.path_analysis: lavaan (N, default) vs Stata (N - 1).

McNulty, Handbook of Regression Modeling in People Analytics, ch. 9: the
chi-square, CFI, TLI and SRMR of the CFA agree with Stata's ``estat gof``
but the RMSEA is smaller by sqrt(N / (N - 1)), since lavaan divides by N.

References, on the two-factor CFA below (N = 250, written to CSV with
``df.to_csv`` and read back by both programs):

Stata 18 MP::

    sem (F1 -> a1 a2 a3) (F2 -> b1 b2 b3), nolog
    estat gof, stats(all)
    chi2_ms 24.3237762354702   rmsea .0905243988374106
    lb90 .0507501794535376     ub90 .132782597186594

R lavaan 0.6-21, ``fitmeasures(cfa("F1 =~ a1 + a2 + a3\\nF2 =~ b1 + b2 + b3"))``::

    chisq 24.3237762356485   rmsea 0.0903431686284262
    rmsea.ci.lower 0.0506486578360999   rmsea.ci.upper 0.1325167751657314

The interval bounds solve a noncentral chi-square equation numerically in
all three programs; lavaan's lower bound differs from ours by 1.6e-6
relative (its root-finder tolerance), hence 1e-5 for that comparison.
"""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

MODEL = "F1 =~ a1 + a2 + a3\nF2 =~ b1 + b2 + b3"


def _data() -> pd.DataFrame:
    rng = np.random.default_rng(20261209)
    n = 250
    f1 = rng.normal(size=n)
    f2 = 0.5 * f1 + rng.normal(size=n)
    d = {}
    for j, lam in enumerate([1.0, 0.8, 0.6]):
        d[f"a{j + 1}"] = lam * f1 + rng.normal(scale=0.8, size=n)
    for j, lam in enumerate([1.0, 0.7, 0.9]):
        d[f"b{j + 1}"] = lam * f2 + rng.normal(scale=0.8, size=n)
    d["a3"] = d["a3"] + 0.3 * d["b1"]  # misspecified, so RMSEA > 0
    return pd.DataFrame(d).round(4)


@pytest.fixture(scope="module")
def data():
    return _data()


def test_default_is_lavaan(data):
    f = sp.path_analysis(MODEL, data).fit
    assert f["chisq"] == pytest.approx(24.3237762356485, rel=1e-9)
    assert f["rmsea"] == pytest.approx(0.0903431686284262, rel=1e-9)
    assert f["rmsea_ci_lower"] == pytest.approx(0.0506486578360999, rel=1e-5)
    assert f["rmsea_ci_upper"] == pytest.approx(0.1325167751657314, rel=1e-6)


def test_n_minus_1_is_stata_estat_gof(data):
    f = sp.path_analysis(MODEL, data, rmsea_divisor="n-1").fit
    assert f["chisq"] == pytest.approx(24.3237762354702, rel=1e-9)
    assert f["rmsea"] == pytest.approx(0.0905243988374106, rel=1e-9)
    assert f["rmsea_ci_lower"] == pytest.approx(0.0507501794535376, rel=1e-6)
    assert f["rmsea_ci_upper"] == pytest.approx(0.132782597186594, rel=1e-6)


def test_divisor_changes_only_the_rmsea_by_the_known_factor(data):
    a = sp.path_analysis(MODEL, data).fit
    b = sp.path_analysis(MODEL, data, rmsea_divisor="n-1").fit
    factor = np.sqrt(250 / 249)
    for key in ("rmsea", "rmsea_ci_lower", "rmsea_ci_upper"):
        assert b[key] == pytest.approx(a[key] * factor, rel=1e-12)
    for key in ("chisq", "cfi", "tli", "srmr", "logl", "aic", "bic"):
        assert b[key] == a[key]


def test_bad_divisor_is_refused(data):
    with pytest.raises(MethodIncompatibility):
        sp.path_analysis(MODEL, data, rmsea_divisor="n-2")
