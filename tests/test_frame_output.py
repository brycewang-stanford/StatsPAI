"""sp.set_frame_output: polars tables for user code (GitHub #61).

The default pandas mode must hand back the very objects the functions
built (the provenance tracers leave ``_frame_output.py`` out of the
estimation path on that ground). In polars mode, the tables user code
receives hold the same values as the pandas tables, with an informative
index moved into a column, while StatsPAI's calls to itself still see
pandas.
"""

from __future__ import annotations

import pickle
import threading
import warnings
from typing import NamedTuple

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai import _frame_output as fo
from statspai.exceptions import MethodIncompatibility

pl = pytest.importorskip("polars")
pytest.importorskip("pyarrow")


@pytest.fixture(autouse=True)
def _pandas_after_each_test():
    yield
    fo._GLOBAL = "pandas"


@pytest.fixture
def issue_frame():
    # The example of GitHub #61.
    return pl.DataFrame(
        {
            "y": [4, 1, 5, 3, 9, 6, 8, 7],
            "treat": [1, 0, 1, 0, 1, 0, 1, 0],
            "x": [2, 3, 5, 4, 8, 6, 7, 9],
            "ps": [0.22, 0.21, 0.45, 0.47, 0.68, 0.67, 0.81, 0.83],
        }
    )


def _match(df):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.match(
            df, y="y", treat="treat", covariates=["x"], pscore="ps", replace=False
        )


def _fit(df):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.regress("y ~ treat + x", data=df)


def test_default_is_pandas_and_hands_back_the_same_objects(issue_frame):
    assert sp.get_frame_output() == "pandas"
    m = _match(issue_frame)
    assert type(m.matched_data) is pd.DataFrame
    assert m.matched_data is m.__dict__["matched_data"]
    value = {"a": pd.DataFrame({"x": [1]})}
    assert fo.shim_out(value, sp.regress) is value
    assert fo.at_boundary(value) is value


def test_matched_data_is_polars_with_the_same_values(issue_frame):
    m = _match(issue_frame)
    expected = m.matched_data
    sp.set_frame_output("polars")
    got = m.matched_data
    assert isinstance(got, pl.DataFrame)
    pd.testing.assert_frame_equal(got.to_pandas(), expected, check_dtype=False)
    # the call the issue wanted to write
    kept = got.filter(pl.col("_weight") > 0)
    assert kept.height == int((expected["_weight"] > 0).sum())


def test_positive_weight_filter_excludes_unmatched_controls(issue_frame):
    # The four treated rows use four controls, leaving the fifth unused.
    extra = pl.DataFrame({"y": [10], "treat": [0], "x": [11], "ps": [0.99]})
    m = _match(issue_frame.vstack(extra))
    expected = pl.from_pandas(m.matched_data)
    with sp.set_frame_output("polars"):
        matched = m.matched_data
    kept = matched.filter(pl.col("_weight") > 0)
    assert kept.select(issue_frame.columns).equals(issue_frame)
    assert matched.equals(expected)


def test_full_match_accepts_the_original_polars_frame(issue_frame):
    m = sp.match(
        issue_frame, y="y", treat="treat", covariates=["x"], method="full", pscore="ps"
    )
    expected = m.matched_data(issue_frame.to_pandas())
    with sp.set_frame_output("polars"):
        got = m.matched_data(issue_frame)
    assert got.equals(pl.from_pandas(expected))


def test_tidy_and_glance_are_polars_with_the_same_values(issue_frame):
    fit = _fit(issue_frame)
    tidy, glance = fit.tidy(), fit.glance()
    with sp.set_frame_output("polars"):
        tidy_pl, glance_pl = fit.tidy(), fit.glance()
    assert isinstance(tidy_pl, pl.DataFrame) and isinstance(glance_pl, pl.DataFrame)
    pd.testing.assert_frame_equal(tidy_pl.to_pandas(), tidy, check_dtype=False)
    assert glance_pl.columns == [str(c) for c in glance.columns]


def test_itcv_impacts_keep_the_control_names_in_a_column(issue_frame):
    fit = _fit(issue_frame)
    impacts = sp.itcv(fit, "treat")["impacts"]
    assert impacts.index.name == "control"
    sp.set_frame_output("polars")
    out = sp.itcv(fit, "treat")
    assert isinstance(out["impacts"], pl.DataFrame)
    assert out["impacts"].get_column("control").to_list() == list(impacts.index)
    np.testing.assert_array_equal(
        out["impacts"].get_column("impact").to_numpy(), impacts["impact"].to_numpy()
    )
    assert out["itcv"] == sp.itcv(fit, "treat")["itcv"]  # scalars untouched


def test_statspai_calls_to_itself_still_see_pandas(issue_frame):
    fit = _fit(issue_frame)
    m = _match(issue_frame)
    table_text = str(sp.regtable(fit))
    latex = fit.to_latex()
    balance = str(m.summary()) if hasattr(m, "summary") else ""
    with sp.set_frame_output("polars"):
        assert str(sp.regtable(fit)) == table_text
        assert fit.to_latex() == latex
        assert (str(m.summary()) if hasattr(m, "summary") else "") == balance


def test_psmatch2_internal_methods_read_pandas_matched_data():
    rng = np.random.default_rng(7)
    n = 300
    x = rng.normal(size=n)
    treat = (x + rng.normal(size=n) > 0).astype(int)
    df = pl.DataFrame({"x": x, "treat": treat, "y": x + treat + rng.normal(size=n)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.psmatch2(df, treat="treat", covariates=["x"], y="y")
        before = r.pstest().to_dict()
        with sp.set_frame_output("polars"):
            assert isinstance(r.matched_data, pl.DataFrame)
            assert r.pstest().to_dict() == before


def test_with_block_is_local_and_restores():
    sp.set_frame_output("pandas")
    with sp.set_frame_output("polars"):
        assert sp.get_frame_output() == "polars"
        sp.set_frame_output("pandas")  # inside the block: lasts to its end
        assert sp.get_frame_output() == "pandas"
    assert sp.get_frame_output() == "pandas"
    sp.set_frame_output("polars")  # statement form: for the session
    assert sp.get_frame_output() == "polars"
    with sp.set_frame_output("pandas"):
        assert sp.get_frame_output() == "pandas"
    assert sp.get_frame_output() == "polars"


def test_pandas_override_applies_to_all_result_tables(issue_frame):
    sp.set_frame_output("polars")
    fit = _fit(issue_frame)
    m = _match(issue_frame)
    with sp.set_frame_output("pandas"):
        assert isinstance(m.matched_data, pd.DataFrame)
        assert isinstance(fit.tidy(), pd.DataFrame)
        assert isinstance(sp.itcv(fit, "treat")["impacts"], pd.DataFrame)
    assert isinstance(sp.itcv(fit, "treat")["impacts"], pl.DataFrame)


def test_nested_blocks_restore_the_outer_setting(issue_frame):
    fit = _fit(issue_frame)
    with sp.set_frame_output("polars"):
        with sp.set_frame_output("pandas") as inner:
            assert inner.previous == "polars"
            assert isinstance(fit.tidy(), pd.DataFrame)
        assert sp.get_frame_output() == "polars"
        assert isinstance(fit.tidy(), pl.DataFrame)
    assert sp.get_frame_output() == "pandas"


def test_reusing_an_output_setting_restores_each_enclosing_block():
    setting = sp.set_frame_output("polars")
    with setting:
        assert sp.get_frame_output() == "polars"
    assert sp.get_frame_output() == "pandas"
    with sp.set_frame_output("pandas"):
        with setting:
            assert sp.get_frame_output() == "polars"
        assert sp.get_frame_output() == "pandas"


def test_with_block_does_not_reach_other_threads():
    seen = {}

    def other():
        seen["kind"] = sp.get_frame_output()

    with sp.set_frame_output("polars"):
        t = threading.Thread(target=other)
        t.start()
        t.join()
    assert seen["kind"] == "pandas"


def test_unknown_kind_is_refused_without_changing_anything():
    with pytest.raises(MethodIncompatibility):
        sp.set_frame_output("arrow")  # type: ignore[arg-type]
    assert sp.get_frame_output() == "pandas"


class _Pair(NamedTuple):
    table: pd.DataFrame
    n: int


def test_containers_and_index_rules():
    frame = pd.DataFrame({"v": [1.0, 2.0, 3.0]}, index=[4, 9, 11])  # row labels
    named = pd.DataFrame({"v": [1.0, 2.0]}, index=pd.Index(["a", "b"], name="term"))
    labels = pd.DataFrame({"v": [1.0, 2.0]}, index=["a", "b"])
    multi = pd.DataFrame(
        {"v": [1.0, 2.0]},
        index=pd.MultiIndex.from_tuples([("g", 1), ("h", 2)], names=["grp", "t"]),
    )
    numbered = pd.DataFrame({0: [1.0], 1: [2.0]})
    pair = _Pair(frame, 3)
    fo._GLOBAL = "polars"
    out = fo._convert(
        {"f": frame, "n": named, "l": labels, "m": multi, "k": numbered}, "t"
    )
    assert out["f"].columns == ["v"]  # unnamed integer index dropped
    assert out["n"].columns == ["term", "v"]
    assert out["n"].get_column("term").to_list() == ["a", "b"]
    assert out["l"].columns == ["index", "v"]
    assert out["m"].columns == ["grp", "t", "v"]
    assert out["k"].columns == ["0", "1"]
    as_list = fo._convert([frame, 1], "t")
    as_tuple = fo._convert((frame, 1), "t")
    assert type(as_list) is list and isinstance(as_list[0], pl.DataFrame)
    assert type(as_tuple) is tuple and isinstance(as_tuple[0], pl.DataFrame)
    assert fo._convert(pair, "t") is pair  # a result type, not a bundle


def test_a_table_polars_cannot_hold_raises():
    bad = pd.DataFrame({"mixed": [1, "a", object()]})
    with pytest.raises(MethodIncompatibility):
        fo._as_polars(bad, "sp.example()")


def test_pickled_result_keeps_matched_data(issue_frame):
    m = _match(issue_frame)
    back = pickle.loads(pickle.dumps(m))
    pd.testing.assert_frame_equal(back.matched_data, m.matched_data)
    fit = _fit(issue_frame)
    plain = sp.CausalResult.__new__(sp.CausalResult)
    assert not hasattr(plain, "matched_data")
    assert not hasattr(fit, "matched_data")


def test_every_result_table_method_is_wrapped():
    # tidy / glance reached through the mixin, attach_result_protocol and
    # the two core result classes, subclasses included.
    from statspai.core.results import CausalResult, EconometricResults
    from statspai.did._equivalence import EquivalenceResult

    for cls in (EconometricResults, CausalResult, EquivalenceResult):
        for name in ("tidy", "glance"):
            assert getattr(getattr(cls, name), "__statspai_frame_output__", False)

    class Sub(EconometricResults):
        def tidy(self, conf_level=None):  # noqa: ANN001
            return pd.DataFrame({"term": ["x"]})

    assert getattr(Sub.tidy, "__statspai_frame_output__", False)
