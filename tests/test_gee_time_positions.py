"""``sp.gee(time=, gaps=)``: where the rows sit in time, and what is refused.

The numbers are held to Stata and R in
``tests/reference_parity/test_gee_time_parity.py``.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility, StatsPAIWarning


def _panel(n=80, periods=5, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame(
        {
            "id": np.repeat(np.arange(n), periods),
            "t": np.tile(np.arange(1, periods + 1), n),
        }
    )
    d["x"] = rng.normal(size=len(d))
    noise = rng.normal(size=(n, periods))
    for j in range(1, periods):
        noise[:, j] = 0.7 * noise[:, j - 1] + np.sqrt(1 - 0.49) * noise[:, j]
    d["y"] = 1 + 0.5 * d.x + noise.ravel()
    return d


def _gee(d, corstr, **kw):
    return sp.gee("y ~ x", d, id="id", corstr=corstr, **kw)


def _quiet(d, corstr, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _gee(d, corstr, **kw)


def _same(a, b):
    np.testing.assert_allclose(a.params, b.params, rtol=1e-12)
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-12)


@pytest.mark.parametrize("corstr", ["unstructured", "ar1", "ar2"])
def test_balanced_panels_do_not_depend_on_time_or_gaps(corstr):
    d = _panel()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        base = _gee(d, corstr)
        for gaps in ("drop", "lag", "position"):
            _same(_gee(d, corstr, time="t", gaps=gaps), base)


@pytest.mark.parametrize("corstr", ["independence", "exchangeable"])
def test_structures_without_an_order_ignore_time(corstr):
    d = _panel().sample(frac=0.7, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _same(_gee(d, corstr, time="t"), _gee(d, corstr))


def test_a_late_entrant_is_placed_at_its_own_periods():
    """Late entry is missing data: the estimated correlation of periods 1 and
    2 comes from the units seen in both, not from first and second rows."""
    d = _panel(n=400)
    late = d[(d.id >= 200) | (d.t >= 3)]
    fit = _gee(late, "unstructured", time="t")
    assert fit.model_info["time_positions"] == [1, 2, 3, 4, 5]
    only = _gee(late[late.id >= 200], "unstructured", time="t")
    a = fit.model_info["working_correlation"][0, 1]
    b = only.model_info["working_correlation"][0, 1]
    assert abs(a - b) < 0.05
    assert fit.data_info["nobs"] == len(late)


@pytest.mark.parametrize("corstr", ["unstructured", "ar1"])
def test_time_of_any_type_gives_one_answer(corstr):
    d = _panel(n=300)
    d = d[(d.id % 3 > 0) | (d.t >= 3)]
    base = _quiet(d, corstr, time="t")
    months = pd.to_datetime([f"2020-{m:02d}-01" for m in range(1, 6)])
    d["month"] = months[d.t - 1]
    d["wave"] = d.t.map(lambda t: f"w{t}")
    names = ["first", "second", "third", "fourth", "fifth"]
    d["cat"] = pd.Categorical(
        d.t.map(dict(zip(range(1, 6), names))), categories=names, ordered=True
    )
    d["biennial"] = 2000 + 2 * d.t
    for name in ("month", "wave", "cat", "biennial"):
        _same(_quiet(d, corstr, time=name), base)


def test_gapped_clusters_are_left_out_with_a_warning():
    d = _panel()
    d = d[~((d.id < 10) & (d.t == 3))]
    with pytest.warns(StatsPAIWarning, match="10 of 80") as record:
        fit = _gee(d, "ar1", time="t")
    assert record[0].filename == __file__
    assert fit.model_info["n_groups_dropped"] == 10
    assert fit.model_info["n_obs_dropped"] == 40
    _same(fit, _gee(d[d.id >= 10], "ar1", time="t"))
    for gaps in ("lag", "position"):
        kept = _gee(d, "ar1", time="t", gaps=gaps)
        assert kept.data_info["nobs"] == len(d)
        assert kept.model_info["n_groups_dropped"] == 0


def test_lag_reads_the_distance():
    """Every unit seen in periods 1, 2 and 5: lag one comes from the pair
    (1, 2) alone, and the working correlation of 2 and 5 is alpha cubed."""
    d = _panel(n=300)
    d = d[d.t.isin([1, 2, 5])]
    fit = _gee(d, "ar1", time="t", gaps="lag")
    alpha = float(fit.model_info["corr_alpha"])
    R = fit.model_info["working_correlation"]
    np.testing.assert_allclose(R[0, 4], alpha**4, rtol=1e-12)
    assert 0.55 < alpha < 0.85
    # taken as consecutive, periods 2 and 5 pull the lag-one estimate down
    assert float(
        _quiet(d, "ar1", time="t", gaps="position").model_info["corr_alpha"]
    ) < (alpha - 0.1)


def test_all_clusters_gapped_is_an_error_with_a_way_out():
    d = _panel()
    d = d[d.t.isin([1, 2, 5])]
    with pytest.raises(DataInsufficient, match="not observed every") as err:
        _gee(d, "ar1", time="t")
    assert "gaps='lag'" in err.value.recovery_hint


def test_unequal_clusters_without_time_are_called_out():
    d = _panel()
    d = d[(d.id >= 5) | (d.t >= 3)]
    with pytest.warns(StatsPAIWarning, match="between 3 and 5 rows"):
        _gee(d, "ar1")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _gee(d, "ar1", time="t")
        _gee(d, "exchangeable")


def test_a_pair_never_observed_together_is_nan_not_zero():
    d = _panel(n=200)
    d = d[np.where(d.id < 100, d.t != 1, d.t != 5)]
    with pytest.warns(StatsPAIWarning, match="never observed"):
        fit = _gee(d, "unstructured", time="t")
    R = fit.model_info["working_correlation"]
    assert np.isnan(R[0, 4]) and np.isnan(R).sum() == 2
    assert np.all(np.isfinite(fit.params)) and np.all(np.isfinite(fit.std_errors))


def test_refusals():
    d = _panel()
    twice = pd.concat([d, d.iloc[[7]]])
    for corstr in ("ar1", "unstructured"):
        with pytest.raises(MethodIncompatibility, match="repeat a value"):
            _gee(twice, corstr, time="t")
    _gee(twice, "exchangeable", time="t")
    with pytest.raises(MethodIncompatibility, match="gaps="):
        _gee(d, "ar1", time="t", gaps="skip")
    uneven = d.assign(t=d.t + 0.5 * ((d.id < 5) & (d.t == 5)))
    with pytest.raises(MethodIncompatibility, match="whole multiples"):
        _gee(uneven, "ar1", time="t", gaps="lag")


def test_too_few_pairs_for_the_divisor():
    d = _panel()
    d = d[(d.t != 1) | (d.id < 2)]
    with pytest.raises(DataInsufficient, match="N - p divisor"):
        _gee(d, "unstructured", time="t")


def test_stata_force_and_a_missing_time_variable_are_translated():
    out = sp.from_stata("xtgee y x, i(id) t(t) corr(ar 1) force vce(robust)")
    assert out["arguments"]["gaps"] == "position"
    assert out["untranslated_options"] == []
    out = sp.from_stata("xtgee y x, i(id) t(t) corr(unstructured) vce(robust)")
    assert out["arguments"]["time"] == "t" and "gaps" not in out["arguments"]
    out = sp.from_stata("xtgee y x, i(id) corr(unstructured) vce(robust)")
    assert any("time=" in n for n in out["semantics"])
    out = sp.from_stata("xtgee y x, i(id) vce(robust)")
    assert not any("time=" in n for n in out["semantics"])
