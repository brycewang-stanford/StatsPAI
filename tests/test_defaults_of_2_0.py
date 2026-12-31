"""The defaults that StatsPAI 2.0 changed (announced in 1.70, ``MIGRATION.md``).

A call that names nothing gives the numbers of the new value, says nothing,
and the old value still gives the old numbers.
"""

import inspect
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 900
    x = rng.uniform(-1, 1, n)
    z = rng.normal(size=n)
    frame = pd.DataFrame({"x": x, "z": z, "g": rng.integers(0, 40, n)})
    frame["m"] = rng.integers(0, 2, n)
    frame["y"] = 0.4 * (x >= 0) + x + np.maximum(x, 0) + rng.normal(0, 0.5, n)
    # Errors whose spread grows with the instrument, so that the classic and
    # the robust Anderson-Rubin tests are different numbers.
    frame["d"] = z + rng.normal(size=n)
    frame["w"] = 0.5 * frame["d"] + (0.3 + np.abs(z)) * rng.normal(size=n)
    return frame


@pytest.fixture(scope="module")
def tied(data):
    return data.assign(x=data["x"].round(2))


def _silent(fn, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        return fn(*args, **kw)


def _numbers(result):
    return result.estimate, result.se


@pytest.mark.parametrize("call", [sp.rdrobust, sp.rd, sp.rdd, sp.rkd])
def test_rd_follows_the_current_release_of_rdrobust(call, tied):
    names = {"running": "x"} if call is sp.rdd else {"x": "x"}
    default = _silent(call, tied, y="y", **names)
    new = call(tied, y="y", rdrobust_version="4.1.4", **names)
    old = call(tied, y="y", rdrobust_version="4.0.0", **names)
    assert _numbers(default) == _numbers(new)
    assert 1e-6 < abs(old.estimate / new.estimate - 1) < 0.05


def test_rdbwselect(tied):
    default = _silent(sp.rdbwselect, tied, y="y", x="x")
    new = sp.rdbwselect(tied, y="y", x="x", rdrobust_version="4.1.4")
    pd.testing.assert_frame_equal(default, new)


@pytest.mark.parametrize("moderator", ["m", "z"])
def test_rdhte_selects_the_bandwidth_of_the_release(moderator, tied):
    kw = dict(y="y", x="x", z=moderator)

    def bandwidths(**extra):
        h = sp.rdbwhte(tied, **kw, **extra)
        return [h] if np.isscalar(h) else h["h_left"].tolist()

    assert bandwidths() == bandwidths(rdrobust_version="4.1.4")
    assert bandwidths() != bandwidths(rdrobust_version="4.0.0")
    fit = _silent(sp.rdhte, tied, **kw)
    new = sp.rdhte(tied, rdrobust_version="4.1.4", **kw)
    old = sp.rdhte(tied, rdrobust_version="4.0.0", **kw)
    assert _numbers(fit) == _numbers(new) != _numbers(old)
    assert fit.model_info["rdrobust_version"] == "4.1.4"
    if moderator == "z":
        # One bandwidth for everyone: that of the ordinary selector.
        same = sp.rdbwselect(tied, y="y", x="x", vce="hc3")
        assert bandwidths()[0] == pytest.approx(same["h_left"].iloc[0], rel=1e-12)


@pytest.mark.parametrize("fn", [sp.rdhte, sp.rdbwhte])
def test_rdhte_refuses_an_unknown_release(fn, tied):
    with pytest.raises(MethodIncompatibility, match="3.0"):
        fn(tied, y="y", x="x", z="m", rdrobust_version="3.0")


def test_rkd_uses_nearest_neighbour_residuals(data):
    default = _silent(sp.rkd, data, y="y", x="x")
    assert _numbers(default) == _numbers(sp.rkd(data, y="y", x="x", vce="nn"))
    assert default.se != sp.rkd(data, y="y", x="x", vce="hc1").se
    direct = sp.rdrobust(data, y="y", x="x", deriv=1, p=2)
    assert default.estimate == pytest.approx(direct.estimate, rel=1e-12)
    assert default.se == pytest.approx(direct.se, rel=1e-12)


def test_rkd_with_clusters_is_the_same_under_either_value(data):
    default = _silent(sp.rkd, data, y="y", x="x", cluster="g")
    for vce in ("nn", "hc1", "cluster g"):
        kw = {} if vce.startswith("cluster") else {"cluster": "g"}
        other = sp.rkd(data, y="y", x="x", vce=vce, **kw)
        assert _numbers(other) == _numbers(default)


def test_iv_diag_tests_follow_vcov(data):
    kw = dict(y="w", endog="d", instruments="z", n_boot=0)
    default = _silent(sp.iv_diag, data, **kw)
    vcov = sp.iv_diag(data, test_vcov="vcov", **kw)
    classic = sp.iv_diag(data, test_vcov="classic", **kw)
    pd.testing.assert_frame_equal(default.to_frame(), vcov.to_frame())
    assert default.ar_stat < 0.8 * classic.ar_stat
    assert default.se_2sls == classic.se_2sls
    # With homoskedastic standard errors the tests are homoskedastic too.
    both = [
        sp.iv_diag(data, vcov="classic", test_vcov=t, **kw) for t in (None, "classic")
    ]
    pd.testing.assert_frame_equal(both[0].to_frame(), both[1].to_frame())


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(1)
    rows = [(u, t, rng.normal(u + 0.1 * t)) for u in range(6) for t in range(10)]
    return pd.DataFrame(rows, columns=["u", "t", "y"])


_PANEL = dict(outcome="y", unit="u", time="t", treated_unit=0, treatment_time=7)


@pytest.mark.parametrize("method", ["discos", "distributional"])
def test_synth_refuses_one_value_per_cell_for_discos(method, panel):
    with pytest.raises(MethodIncompatibility, match="one value"):
        sp.synth(panel, method=method, placebo=False, **_PANEL)
    several = pd.concat([panel.assign(y=panel["y"] + e) for e in range(-4, 5)])
    fit = _silent(sp.synth, several, method=method, placebo=False, **_PANEL)
    assert np.isfinite(fit.estimate)


def test_synth_compare_leaves_discos_out_of_an_aggregate_panel(panel, monkeypatch):
    from statspai.synth import compare

    monkeypatch.setattr(compare, "_ALL_METHODS", ["classic", "discos"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = sp.synth_compare(panel, placebo=False, **_PANEL)
    assert found.comparison_table["method"].tolist() == ["classic"]


def test_no_estimator_names_the_old_release_as_its_default():
    for name in ("rdrobust", "rdbwselect", "rkd", "rdhte", "rdbwhte"):
        spec = inspect.signature(getattr(sp, name)).parameters["rdrobust_version"]
        assert spec.default is None, name
