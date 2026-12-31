"""Defaults that StatsPAI 2.0 changes (``docs/guides/stability.md``).

1.70 keeps every number. A call that relies on one of these defaults gets one
``FutureWarning`` at the caller's line; naming either value is silent, and the
old value named gives the same numbers as the default.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 900
    x = rng.uniform(-1, 1, n)
    z = rng.normal(size=n)
    frame = pd.DataFrame({"x": x, "z": z, "g": rng.integers(0, 40, n)})
    frame["y"] = 0.4 * (x >= 0) + x + np.maximum(x, 0) + rng.normal(0, 0.5, n)
    frame["d"] = z + rng.normal(size=n)
    return frame


@pytest.fixture(scope="module")
def tied(data):
    return data.assign(x=data["x"].round(2))


def _announced(fn, *args, **kw):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = fn(*args, **kw)
    # matplotlib and pandas send FutureWarnings of their own.
    hits = [
        w
        for w in record
        if issubclass(w.category, FutureWarning) and "site-packages" not in w.filename
    ]
    assert all("StatsPAI 2.0" in str(w.message) for w in hits)
    assert all(w.filename == __file__ for w in hits)
    return result, [str(w.message) for w in hits]


@pytest.mark.parametrize("call", [sp.rdrobust, sp.rd, sp.rdd])
def test_rdrobust_release_is_announced_on_a_score_with_ties(call, tied):
    names = {"running": "x"} if call is sp.rdd else {"x": "x"}
    default, said = _announced(call, tied, y="y", **names)
    assert len(said) == 1 and "rdrobust_version='4.1.4'" in said[0]
    old, said = _announced(call, tied, y="y", rdrobust_version="4.0.0", **names)
    assert said == [] and (old.estimate, old.se) == (default.estimate, default.se)
    new, said = _announced(call, tied, y="y", rdrobust_version="4.1.4", **names)
    assert said == [] and 1e-6 < abs(new.estimate / default.estimate - 1) < 1e-2


def test_without_ties_the_two_releases_agree_and_nothing_is_said(data):
    default, said = _announced(sp.rdrobust, data, y="y", x="x")
    new = sp.rdrobust(data, y="y", x="x", rdrobust_version="4.1.4")
    assert said == [] and new.estimate == pytest.approx(default.estimate, rel=1e-6)


def test_nothing_is_said_where_the_release_cannot_matter(tied):
    default, said = _announced(sp.rdrobust, tied, y="y", x="x", h=0.3, vce="hc0")
    new = sp.rdrobust(tied, y="y", x="x", h=0.3, vce="hc0", rdrobust_version="4.1.4")
    assert said == [] and new.estimate == pytest.approx(default.estimate, rel=1e-12)


def test_an_estimator_that_calls_rdrobust_itself_stays_silent(tied):
    assert _announced(sp.rdplacebo, tied, y="y", x="x")[1] == []


def test_rdbwselect(tied):
    default, said = _announced(sp.rdbwselect, tied, y="y", x="x")
    assert len(said) == 1 and "rdbwselect" in said[0]
    old, said = _announced(sp.rdbwselect, tied, y="y", x="x", rdrobust_version="4.0.0")
    assert said == []
    pd.testing.assert_frame_equal(pd.DataFrame(old), pd.DataFrame(default))


def test_rkd_vce(data):
    default, said = _announced(sp.rkd, data, y="y", x="x")
    assert len(said) == 1 and "vce='nn'" in said[0]
    for spelling in ("hc1", "HC1", "robust"):
        old, said = _announced(sp.rkd, data, y="y", x="x", vce=spelling)
        assert said == [] and (old.estimate, old.se) == (default.estimate, default.se)
    assert _announced(sp.rkd, data, y="y", x="x", vce="nn")[1] == []


def test_rkd_with_clusters_does_not_change(data):
    default, said = _announced(sp.rkd, data, y="y", x="x", cluster="g")
    nn = sp.rkd(data, y="y", x="x", cluster="g", vce="nn")
    stata = sp.rkd(data, y="y", x="x", vce="cluster g")
    assert said == []
    for other in (nn, stata):
        assert (other.estimate, other.se) == (default.estimate, default.se)


def test_rkd_refuses_an_unknown_vce(data):
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="nope"):
        sp.rkd(data, y="y", x="x", vce="nope")


def test_iv_diag_test_vcov(data):
    kw = dict(y="y", endog="d", instruments="z", n_boot=0)
    default, said = _announced(sp.iv_diag, data, **kw)
    assert len(said) == 1 and "test_vcov='vcov'" in said[0]
    old, said = _announced(sp.iv_diag, data, test_vcov="classic", **kw)
    assert said == []
    pd.testing.assert_frame_equal(old.to_frame(), default.to_frame())
    for extra in ({"cluster": "g"}, {"vcov": "classic"}, {"test_vcov": "vcov"}):
        assert _announced(sp.iv_diag, data, **extra, **kw)[1] == []


@pytest.mark.parametrize("method", ["discos", "distributional"])
def test_synth_discos_on_one_value_per_unit_and_period(method):
    rng = np.random.default_rng(1)
    rows = [(u, t, rng.normal(u + 0.1 * t)) for u in range(6) for t in range(10)]
    panel = pd.DataFrame(rows, columns=["u", "t", "y"])
    kw = dict(outcome="y", unit="u", time="t", treated_unit=0, treatment_time=7)
    said = _announced(sp.synth, panel, method=method, placebo=False, **kw)[1]
    assert len(said) == 1 and "refuses" in said[0]
    several = pd.concat([panel.assign(y=panel["y"] + e) for e in range(-4, 5)])
    assert _announced(sp.synth, several, method=method, placebo=False, **kw)[1] == []
