"""``sp.power_onecorrelation`` against Stata 18 ``power onecorrelation``.

Fisher's z test of one correlation. Every number below was produced by the
Stata command quoted next to it (``display %18.12f r(...)``, or the 8-digit
``r(pss_table)`` where marked).
"""

import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility


def test_power_two_sided():
    # power onecorrelation 0 0.3, n(50) -> r(power)
    r = sp.power_onecorrelation(n=50, effect_size=0.3)
    assert r.power == pytest.approx(0.564367638964, abs=1e-11)
    # power onecorrelation 0 0.3, n(50 100) -> r(pss_table) (8 digits)
    grid = sp.power_onecorrelation(n=[50, 100], effect_size=0.3).power
    assert grid == pytest.approx([0.56436764, 0.86180215], abs=5e-9)


def test_power_one_sided():
    # power onecorrelation 0.2 0.5, n(40) onesided -> 0.678415014612
    r = sp.power_onecorrelation(n=40, effect_size=0.5, r0=0.2, alternative="greater")
    assert r.power == pytest.approx(0.678415014612, abs=1e-11)


def test_sample_size():
    # power onecorrelation 0 0.3, power(0.8) -> N = 85;
    # with nfractional -> 84.927610442036
    r = sp.power_onecorrelation(effect_size=0.3, power=0.8)
    assert r.n == 85
    assert r.params["n_exact"] == pytest.approx(84.927610442036, abs=1e-9)
    assert r.power >= 0.8


def test_detectable_correlation():
    # power onecorrelation 0, n(100) power(0.8) -> r(ra) = 0.277025588664
    r = sp.power_onecorrelation(n=100, power=0.8)
    assert r.effect_size == pytest.approx(0.277025588664, abs=1e-11)
    # power onecorrelation 0.5, n(60) power(0.9) direction(lower) -> 0.119384907422
    r = sp.power_onecorrelation(n=60, r0=0.5, power=0.9, direction="lower")
    assert r.effect_size == pytest.approx(0.119384907422, abs=1e-11)


def test_edge_cases():
    # at the null value the power is the size of the test
    assert sp.power_onecorrelation(n=30, effect_size=0.0).power == pytest.approx(
        0.05, abs=1e-15
    )
    with pytest.raises(MethodIncompatibility, match="n > 3"):
        sp.power_onecorrelation(n=3, effect_size=0.3)
    with pytest.raises(MethodIncompatibility, match="between -1 and 1"):
        sp.power_onecorrelation(n=30, effect_size=1.0)
    with pytest.raises(MethodIncompatibility, match="two of"):
        sp.power_onecorrelation(effect_size=0.3)
