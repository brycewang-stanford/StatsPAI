"""Finance arithmetic: identities, several rates, refusals."""

import warnings

import numpy as np
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility


def test_two_rates_are_both_found_and_warned_about():
    """-100 + 230/(1+r) - 132/(1+r)^2 = 0 at r = 10% and 20%."""
    with pytest.warns(UserWarning, match="rates give a net present value of zero"):
        assert sp.irr([-100, 230, -132]) == pytest.approx(0.10, abs=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        roots = sp.irr([-100, 230, -132], all_roots=True)
    np.testing.assert_allclose(roots, [0.1, 0.2], atol=1e-12)
    with pytest.warns(UserWarning):
        near = sp.irr([-100, 230, -132], guess=0.5)
    assert near == pytest.approx(0.2, abs=1e-12)


def test_double_rate_and_no_rate():
    # -100 (1+r)^2 + 220 (1+r) - 121 = -(10 (1+r) - 11)^2
    roots = sp.irr([-100, 220, -121], all_roots=True)
    np.testing.assert_allclose(roots, 0.1, atol=1e-6)
    assert np.isnan(sp.irr([1, -1, 1]))
    assert sp.irr([1, -1, 1], all_roots=True).size == 0


def test_every_rate_sets_npv_to_zero():
    rng = np.random.default_rng(0)
    for _ in range(50):
        v = np.r_[-rng.uniform(50, 300), rng.normal(20, 40, 12)]
        for r in sp.irr(v, all_roots=True):
            scale = np.sum(np.abs(v) / (1 + r) ** np.arange(13))
            assert abs(sp.npv(r, v)) < 1e-9 * scale


def test_annuity_identities():
    rate, n = 0.004, 360
    pay = sp.pmt(rate, n, 1000.0)
    assert sp.pv(rate, n, pay) == pytest.approx(1000.0, rel=1e-12)
    assert sp.fv(rate, n, pay, 1000.0) == pytest.approx(0.0, abs=1e-8)
    assert sp.nper(rate, pay, 1000.0) == pytest.approx(n, rel=1e-10)
    assert sp.interest_rate(n, pay, 1000.0, 0.0) == pytest.approx(rate, rel=1e-9)
    per = np.arange(1, n + 1)
    interest, principal = (f(rate, per, n, 1000.0) for f in (sp.ipmt, sp.ppmt))
    np.testing.assert_allclose(interest + principal, pay, rtol=1e-12)
    assert principal.sum() == pytest.approx(-1000.0, rel=1e-10)
    # an annuity due is an ordinary one brought forward by one period
    assert sp.pv(rate, n, pay, when="begin") == pytest.approx(1000 * (1 + rate))
    assert sp.pmt(0.0, 10, 100.0) == pytest.approx(-10.0)


def test_dated_flows():
    days = ["2023-01-01", "2023-07-01", "2024-03-15"]
    r = sp.xirr([-100, 40, 70], days)
    assert sp.xnpv(r, [-100, 40, 70], days) == pytest.approx(0.0, abs=1e-10)
    # 365 days apart: the ordinary rate
    r = sp.xirr([-100, 108], ["2023-01-01", "2024-01-01"])
    assert r == pytest.approx(0.08, abs=1e-12)


def test_dated_flows_equal_the_excel_documentation():
    """Example of the XNPV and XIRR help pages (support.microsoft.com):
    2,086.65 and 37.3362535 per cent."""
    flows = [-10_000, 2750, 4250, 3250, 2750]
    days = ["2008-01-01", "2008-03-01", "2008-10-30", "2009-02-15", "2009-04-01"]
    assert sp.xnpv(0.09, flows, days) == pytest.approx(2086.65, abs=0.005)
    assert sp.xirr(flows, days) == pytest.approx(0.373362535, abs=2e-9)


def test_refusals():
    with pytest.raises(MethodIncompatibility, match="irr"):
        sp.irr([-100, np.nan])
    with pytest.raises(MethodIncompatibility, match="when"):
        sp.pmt(0.1, 5, 100, when="middle")
    with pytest.raises(MethodIncompatibility, match="dates"):
        sp.xnpv(0.1, [-1, 2], ["2023-01-01"])
