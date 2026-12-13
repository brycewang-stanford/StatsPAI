"""sp.assign_portfolios / sp.portfolio_sort: hand-worked cases and identities.

The comparison with R and Stata is in
``reference_parity/test_portfolio_sort_parity.py``.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import (
    AssumptionWarning,
    ColumnNotFound,
    DataInsufficient,
    MethodIncompatibility,
)


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(7)
    periods, units = 48, 60
    size = periods * units
    df = pd.DataFrame(
        {
            "firm": np.tile(np.arange(units), periods),
            "month": np.repeat(
                pd.date_range("2001-01-31", periods=periods, freq="ME"), units
            ),
            "x": rng.normal(size=size),
            "z": rng.normal(size=size),
            "cap": rng.lognormal(size=size),
            "mkt": np.repeat(rng.normal(size=periods), units),
        }
    )
    df["ret"] = 0.5 * df["x"] + 1.5 * df["mkt"] + rng.normal(size=size)
    return df


# --- assign_portfolios ---------------------------------------------------


def _labels(values, **kwargs):
    df = pd.DataFrame({"t": 1, "x": values})
    return sp.assign_portfolios(df, "x", time="t", **kwargs)["portfolio"].tolist()


def test_breakpoint_on_an_observation_follows_ties():
    # 11 values, deciles: every interior breakpoint is an observation
    x = np.arange(1.0, 12.0)
    assert _labels(x, n=10) == [1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert _labels(x, n=10, ties="upper") == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10]


def test_ties_both_is_every_portfolio_whose_closed_interval_holds_the_value():
    # both breakpoints are 1, so the middle stock is in all three portfolios
    df = pd.DataFrame({"t": 1, "x": [0.5, 1.0, 1.0, 1.0, 1.5]}, index=list("abcde"))
    out = sp.assign_portfolios(df, "x", time="t", n=3, ties="both")
    assert out["portfolio"].tolist() == [1, 1, 2, 3, 1, 2, 3, 1, 2, 3, 3]
    assert list(out.index) == list("abbbcccddde")
    # the one-sided rules leave portfolios empty on the same data
    with pytest.warns(AssumptionWarning, match="empty portfolio"):
        one = sp.assign_portfolios(df, "x", time="t", n=3)
    assert set(one["portfolio"]) == {1, 3}


def test_ties_both_keeps_unassigned_rows_and_polars():
    pl = pytest.importorskip("polars")
    df = pd.DataFrame({"t": 1, "x": [1.0, np.nan, 2.0, 3.0], "k": list("abcd")})
    out = sp.assign_portfolios(df, "x", time="t", n=2, ties="both")
    assert out["k"].tolist() == ["a", "b", "c", "c", "d"]
    assert out["portfolio"].isna().tolist() == [False, True, False, False, False]
    back = sp.assign_portfolios(pl.from_pandas(df), "x", time="t", n=2, ties="both")
    assert isinstance(back, pl.DataFrame)
    assert back["k"].to_list() == out["k"].tolist()
    assert back["portfolio"].to_list() == [1, None, 1, 2, 2]


@pytest.mark.parametrize("size", [11, 21, 81, 101, 121, 501])
@pytest.mark.parametrize("method", ["linear", "stata"])
def test_breakpoints_have_no_rounding_error(size, method):
    """Integer data scaled by an awkward constant keep their portfolios."""
    base = np.arange(size, dtype=float)
    for ties in ("lower", "upper"):
        whole = _labels(base * 8, n=10, method=method, ties=ties)
        scaled = _labels(base * 0.1 + 0.3, n=10, method=method, ties=ties)
        assert whole == scaled


def test_groups_are_equal_sized_for_distinct_values():
    rng = np.random.default_rng(0)
    labels = np.array(_labels(rng.permutation(200).astype(float), n=10))
    assert (np.bincount(labels)[1:] == 20).all()


def test_percentile_cuts_and_numpy_methods():
    x = np.arange(1.0, 101.0)
    labels = np.array(_labels(x, cuts=(30, 70)))
    assert np.bincount(labels)[1:].tolist() == [30, 40, 30]
    for method in ("hazen", "weibull", "inverted_cdf"):
        points = np.percentile(x, [30, 70], method=method)
        want = 1 + (x[:, None] > points).sum(axis=1)
        assert _labels(x, cuts=(30, 70), method=method) == want.tolist()


def test_breakpoint_sample_forms():
    df = pd.DataFrame({"t": 1, "x": [1.0, 2, 3, 4, 10, 20], "ex": [1, 1, 1, 1, 3, 3]})
    df["nyse"] = df["ex"] == 1
    want = [1, 1, 2, 2, 2, 2]
    for spec in ("ex == 1", "nyse", df["nyse"], df["nyse"].tolist()):
        got = sp.assign_portfolios(df, "x", time="t", n=2, breakpoint_sample=spec)
        assert got["portfolio"].tolist() == want
    with pytest.raises(MethodIncompatibility, match="True/False"):
        sp.assign_portfolios(df, "x", time="t", breakpoint_sample="ex")
    with pytest.raises(MethodIncompatibility, match="entries for"):
        sp.assign_portfolios(df, "x", time="t", breakpoint_sample=[True])


def test_missing_values_and_periods_are_not_assigned():
    df = pd.DataFrame({"t": [1, 1, 1, np.nan], "x": [1.0, np.nan, 3.0, 2.0]})
    out = sp.assign_portfolios(df, "x", time="t", n=2)
    assert out["portfolio"].isna().tolist() == [False, True, False, True]
    assert str(out["portfolio"].dtype) == "Int64"
    assert "portfolio" not in df  # the input is left alone
    with pytest.raises(DataInsufficient):
        sp.assign_portfolios(df.assign(x=np.nan), "x", time="t")


def test_row_order_and_index_do_not_matter(panel):
    base = sp.assign_portfolios(panel, "x", time="month", n=7)
    mixed = panel.sample(frac=1, random_state=1)
    mixed.index = np.zeros(len(mixed), dtype=int)  # duplicate labels
    got = sp.assign_portfolios(mixed, "x", time="month", n=7)
    keys = ["month", "firm"]
    a = base.sort_values(keys)["portfolio"].tolist()
    assert a == got.sort_values(keys)["portfolio"].tolist()


def test_within_is_a_sort_inside_each_group(panel):
    first = sp.assign_portfolios(panel, "z", time="month", n=3, name="g")
    both = sp.assign_portfolios(first, "x", time="month", n=4, within="g")
    by_hand = first.groupby(["month", "g"], group_keys=False)["x"].apply(
        lambda s: 1
        + (s.to_numpy()[:, None] > s.quantile([0.25, 0.5, 0.75]).to_numpy()).sum(1)
        * pd.Series(1, index=s.index)
    )
    assert (both["portfolio"] == by_hand.reindex(both.index)).all()


def test_time_none_is_one_cross_section(panel):
    got = sp.assign_portfolios(panel, "x", time=None, n=5)["portfolio"]
    want = pd.qcut(panel["x"], 5, labels=False) + 1
    assert (got.to_numpy() == want.to_numpy()).all()


def test_coinciding_breakpoints_warn():
    df = pd.DataFrame({"t": 1, "x": [0.0] * 8 + [1.0, 2.0]})
    with pytest.warns(AssumptionWarning, match="empty portfolio"):
        out = sp.assign_portfolios(df, "x", time="t", n=5)
    assert set(out["portfolio"]) == {1, 5}


def test_polars_frame_comes_back(panel):
    pl = pytest.importorskip("polars")
    frame = pl.DataFrame(
        {"t": [1, 1, 1, 1], "x": [4.0, 1.0, None, 3.0], "s": list("abcd")}
    )
    out = sp.assign_portfolios(frame, "x", time="t", n=2)
    assert isinstance(out, pl.DataFrame)
    assert out["portfolio"].to_list() == [2, 1, None, 1]
    assert out["s"].to_list() == list("abcd")


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(n=1), "at least 2"),
        (dict(n=2.5), "at least 2"),
        (dict(n=3, cuts=(30, 70)), "not both"),
        (dict(cuts=(70, 30)), "increasing"),
        (dict(cuts=(0, 50)), "increasing"),
        (dict(cuts=(0.3, 0.7)), "below 1"),
        (dict(ties="middle"), "ties"),
        (dict(method="type2"), "quantile method"),
        (dict(name="x"), "already has"),
    ],
)
def test_assign_refuses(kwargs, match):
    df = pd.DataFrame({"t": 1, "x": np.arange(10.0)})
    with pytest.raises(MethodIncompatibility, match=match):
        sp.assign_portfolios(df, "x", time="t", **kwargs)


def test_assign_refuses_bad_columns():
    df = pd.DataFrame({"t": 1, "x": [1.0, np.inf, 2.0], "s": list("abc")})
    with pytest.raises(DataInsufficient):
        sp.assign_portfolios(df, "x", time="t")
    with pytest.raises(MethodIncompatibility, match="not numeric"):
        sp.assign_portfolios(df, "s", time="t")
    with pytest.raises(ColumnNotFound):
        sp.assign_portfolios(df, "y", time="t")


# --- portfolio_sort ------------------------------------------------------


def test_one_way_returns_by_hand():
    df = pd.DataFrame(
        {
            "t": [1] * 4 + [2] * 4 + [3] * 4,
            "x": [1.0, 2, 3, 4] * 3,
            "r": [1.0, 3, 5, 9, 0, 0, 2, 4, 1, 1, 4, 8],
            "w": [1.0, 3, 1, 1, 1, 1, 3, 1, 1, 1, 1, 3],
        }
    )
    res = sp.portfolio_sort(df, "r", "x", time="t", n=2, lags=0)
    assert res.returns[1].tolist() == [2.0, 0.0, 1.0]
    assert res.returns[2].tolist() == [7.0, 3.0, 6.0]
    spread = np.array([5.0, 3.0, 5.0])
    assert res.returns["high-low"].tolist() == spread.tolist()
    assert res.estimate == pytest.approx(spread.mean(), rel=1e-14)
    # lags=0: the textbook standard error of a mean
    assert res.se == pytest.approx(spread.std(ddof=1) / np.sqrt(3), rel=1e-12)
    heavy = sp.portfolio_sort(df, "r", "x", time="t", n=2, weights="w", lags=0)
    assert heavy.returns[1].tolist() == [2.5, 0.0, 1.0]
    assert heavy.returns[2].tolist() == [7.0, 2.5, 7.0]
    assert res.breakpoints[50.0].tolist() == [2.5, 2.5, 2.5]


def test_portfolios_add_up_to_the_cross_section(panel):
    """Weighting portfolio returns by their share gives the market return."""
    res = sp.portfolio_sort(panel, "ret", "x", time="month", n=5)
    ports = range(1, 6)
    share = res.counts[ports].div(res.counts[ports].sum(axis=1), axis=0)
    total = (res.returns[ports] * share).sum(axis=1)
    want = panel.groupby("month")["ret"].mean()
    np.testing.assert_allclose(total, want, rtol=0, atol=1e-13)


def test_known_truth(panel):
    """E[ret | quintile] = 0.5 E[x | quintile]; the factor loading is 1.5."""
    res = sp.portfolio_sort(panel, "ret", "x", time="month", n=5, factors="mkt")
    gap = 0.5 * 2 * 1.3998  # mean of the top fifth of a standard normal
    assert abs(res.table.loc["high-low", "alpha"] - gap) < 4 * res.se
    np.testing.assert_allclose(res.loadings.loc[[1, 5], "mkt"], 1.5, atol=0.2)
    assert res.pvalue < 1e-6


def test_default_lags_follow_regress(panel):
    res = sp.portfolio_sort(panel, "ret", "x", time="month", n=5)
    series = pd.DataFrame({"y": res.returns["high-low"].to_numpy()})
    fit = sp.regress("y ~ 1", data=series, robust="hac", hac_small=True)
    assert res.lags == fit.model_info["hac_lags"] == 3
    assert res.se == pytest.approx(float(fit.std_errors.iloc[0]), rel=1e-13)
    fit0 = sp.ttest(series, y="y")
    plain = sp.portfolio_sort(panel, "ret", "x", time="month", n=5, lags=0)
    assert plain.pvalue == pytest.approx(fit0.pvalue, rel=1e-9)


def test_two_way_average_and_spreads(panel):
    res = sp.portfolio_sort(
        panel, "ret", "x", time="month", control="z", n=3, control_n=2
    )
    cells = res.returns
    for p in (1, 2, 3):
        want = (cells[(1, p)] + cells[(2, p)]) / 2
        np.testing.assert_allclose(cells[("average", p)], want, atol=1e-14)
        np.testing.assert_allclose(
            cells[("high-low", p)], cells[(2, p)] - cells[(1, p)], atol=1e-14
        )
    top = cells[("average", 3)] - cells[("average", 1)]
    np.testing.assert_allclose(cells[("average", "high-low")], top, atol=1e-14)
    assert res.estimate == pytest.approx(top.mean(), rel=1e-12)
    cond = sp.portfolio_sort(
        panel,
        "ret",
        "x",
        time="month",
        control="z",
        n=3,
        control_n=2,
        control_sort="dependent",
    )
    # a conditional spread in the control variable is not a controlled one
    assert "high-low" not in cond.table.index.get_level_values("control")
    assert cond.breakpoints.index.names == ["month", "control"]


def test_dependent_sort_equals_two_assignments(panel):
    res = sp.portfolio_sort(
        panel,
        "ret",
        "x",
        time="month",
        control="z",
        n=3,
        control_n=4,
        control_sort="dependent",
    )
    step = sp.assign_portfolios(panel, "z", time="month", n=4, name="c")
    step = sp.assign_portfolios(step, "x", time="month", n=3, within="c")
    want = (
        step.groupby(["month", "c", "portfolio"])["ret"]
        .mean()
        .unstack(["c", "portfolio"])
    )
    for key in want.columns:
        np.testing.assert_allclose(res.returns[key], want[key], atol=1e-13)


def _holds(value, cuts, port):
    """The membership rule itself: B[port-1] <= value <= B[port]."""
    edges = [-np.inf, *cuts, np.inf]
    return edges[port - 1] <= value <= edges[port]


@pytest.mark.parametrize("how", [None, "independent", "dependent"])
@pytest.mark.parametrize("weights", [None, "cap"])
def test_ties_both_returns_follow_the_membership_rule(panel, how, weights):
    df = panel[panel["month"] <= panel["month"].unique()[11]].copy()
    df["x"] = df["x"].round(0)  # bunched: most breakpoints hit many stocks
    df["z"] = df["z"].round(0)
    kwargs = {} if how is None else dict(control="z", control_n=3, control_sort=how)
    res = sp.portfolio_sort(
        df, "ret", "x", time="month", n=4, weights=weights, ties="both", **kwargs
    )
    w = df["cap"] if weights else pd.Series(1.0, index=df.index)
    for month, stocks in df.groupby("month"):
        for c in [None] if how is None else [1, 2, 3]:
            inside = stocks
            if c is not None:
                points = res.control_breakpoints.loc[month]
                inside = stocks[[_holds(v, points, c) for v in stocks["z"]]]
            if how == "dependent":
                cuts = res.breakpoints.loc[(month, c)]
                assert np.allclose(cuts, np.percentile(inside["x"], cuts.index))
            else:
                cuts = res.breakpoints.loc[month]
            for port in range(1, 5):
                held = inside[[_holds(v, cuts, port) for v in inside["x"]]]
                key = port if c is None else (c, port)
                assert res.counts.loc[month, key] == len(held)
                if len(held):
                    expect = np.average(held["ret"], weights=w[held.index])
                    assert res.returns.loc[month, key] == pytest.approx(expect)
    assert res.diagnostics["n_rows_used"] == len(df)
    assert res.diagnostics["n_extra_memberships"] > 0


@pytest.mark.parametrize("how", ["independent", "dependent"])
def test_ties_rules_agree_when_no_value_is_on_a_breakpoint(panel, how):
    # 60 distinct values: no quartile or median falls on one. 30 in each
    # half: none does there either.
    kwargs = dict(
        time="month", n=4, control="z", control_n=2, control_sort=how, weights="cap"
    )
    lower, both = (
        sp.portfolio_sort(panel, "ret", "x", ties=t, **kwargs)
        for t in ("lower", "both")
    )
    assert both.diagnostics["n_extra_memberships"] == 0
    pd.testing.assert_frame_equal(lower.returns, both.returns)
    pd.testing.assert_frame_equal(lower.table, both.table)


def test_a_missing_return_leaves_the_breakpoints_alone(panel):
    gone = panel.copy()
    gone.loc[gone["x"] > 1.5, "ret"] = np.nan
    full = sp.portfolio_sort(panel, "ret", "x", time="month", n=5)
    res = sp.portfolio_sort(gone, "ret", "x", time="month", n=5)
    pd.testing.assert_frame_equal(res.breakpoints, full.breakpoints)
    pd.testing.assert_series_equal(res.returns[1], full.returns[1])
    assert res.diagnostics["n_missing_return"] == int((panel["x"] > 1.5).sum())


def test_a_missing_weight_only_matters_for_the_weighted_average(panel):
    gone = panel.copy()
    gone.loc[::7, "cap"] = np.nan
    res = sp.portfolio_sort(gone, "ret", "x", time="month", n=5, weights="cap")
    full = sp.portfolio_sort(panel, "ret", "x", time="month", n=5)
    pd.testing.assert_frame_equal(res.breakpoints, full.breakpoints)
    assert res.diagnostics["n_missing_weight"] == len(gone.loc[::7])
    zero = sp.portfolio_sort(
        gone.fillna({"cap": 0.0}), "ret", "x", time="month", n=5, weights="cap"
    )
    np.testing.assert_allclose(res.returns, zero.returns, atol=1e-14)


def test_empty_cells_warn_and_the_average_uses_the_rest():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"t": np.repeat(np.arange(30), 12), "x": rng.normal(size=360)})
    df["z"] = df["x"] + 0.2 * rng.normal(size=360)  # the corners are empty
    df["r"] = df["x"] + rng.normal(size=360)
    with pytest.warns(AssumptionWarning, match="period-cells hold"):
        res = sp.portfolio_sort(df, "r", "x", time="t", control="z", n=3, control_n=3)
    cells = res.returns
    want = pd.concat([cells[(g, 1)] for g in (1, 2, 3)], axis=1).mean(axis=1)
    np.testing.assert_allclose(cells[("average", 1)], want, atol=1e-14)
    assert res.diagnostics["n_empty_cells"] > 0


def test_gap_in_a_series_warns():
    df = pd.DataFrame(
        {"t": np.repeat(np.arange(40), 6), "x": np.tile(np.arange(6.0), 40)}
    )
    df["r"] = np.random.default_rng(0).normal(size=240)
    df.loc[(df["t"] == 20) & (df["x"] < 3), "r"] = np.nan
    with pytest.warns(AssumptionWarning, match="missing period"):
        res = sp.portfolio_sort(df, "r", "x", time="t", n=2)
    assert res.n_periods == 39


def test_characteristics_are_means_of_monthly_means(panel):
    res = sp.portfolio_sort(
        panel, "ret", "x", time="month", n=4, characteristics=["x", "cap"]
    )
    step = sp.assign_portfolios(panel, "x", time="month", n=4)
    want = step.groupby(["month", "portfolio"])[["x", "cap"]].mean()
    want = want.groupby("portfolio").mean()
    np.testing.assert_allclose(res.characteristics, want, rtol=1e-12)
    two = sp.portfolio_sort(
        panel,
        "ret",
        "x",
        time="month",
        control="z",
        n=2,
        control_n=2,
        characteristics="cap",
    )
    assert two.characteristics.shape == (4, 1)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(control_sort="dependent"), "need control="),
        (dict(control="z", control_sort="ret"), "control_sort must be"),
        (dict(control_n=3), "need control="),
        (dict(lags=-1), "lags"),
        (dict(lags=1.5), "lags"),
        (dict(alpha=5), "alpha"),
        (dict(factors="cap"), "several values within"),
    ],
)
def test_sort_refuses(panel, kwargs, match):
    with pytest.raises(MethodIncompatibility, match=match):
        sp.portfolio_sort(panel, "ret", "x", time="month", **kwargs)


def test_sort_refuses_bad_data(panel):
    twice = pd.concat([panel, panel.iloc[[0]]], ignore_index=True)
    with pytest.raises(DataInsufficient, match="repeat a unit"):
        sp.portfolio_sort(twice, "ret", "x", time="month", id="firm")
    with pytest.raises(DataInsufficient, match="negative"):
        sp.portfolio_sort(
            panel.assign(cap=-panel["cap"]), "ret", "x", time="month", weights="cap"
        )
    with pytest.raises(DataInsufficient, match="too few"):
        sp.portfolio_sort(
            panel[panel["month"] == panel["month"].min()], "ret", "x", time="month"
        )
    with pytest.raises(DataInsufficient, match="no row"):
        sp.portfolio_sort(panel.assign(x=np.nan), "ret", "x", time="month")


def test_result_surface(panel, tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    for kwargs in ({}, dict(control="z", control_n=2)):
        res = sp.portfolio_sort(
            panel, "ret", "x", time="month", n=3, factors="mkt", **kwargs
        )
        assert "High-low" in res.summary() and "Newey-West" in res.summary()
        assert r"\toprule" in res.to_latex(caption="T", label="tab:t", digits=2)
        assert res.to_markdown(fmt="%.3f").count("|") > 10
        assert res.ci[0] < res.estimate < res.ci[1]
        assert "fama1992cross" in res.cite()
        assert res.to_dict()["n_periods"] == 48
        ax = res.plot()
        lines = 2 if kwargs else 1
        assert len(ax.containers) == lines
        np.testing.assert_allclose(
            ax.containers[0].lines[0].get_ydata(),
            res.grid("mean").iloc[0][[1, 2, 3]].to_numpy(dtype=float),
        )
        book = res.to_excel(str(tmp_path / f"a{lines}.xlsx"))
        assert "returns" in pd.ExcelFile(book).sheet_names
        res.to_word(str(tmp_path / f"a{lines}.docx"))
        assert (tmp_path / f"a{lines}.docx").exists()
        assert "high_low" in repr(res)
    with pytest.raises(MethodIncompatibility):
        res.to_latex(digits=2, fmt="%.2f")
    with pytest.raises(ColumnNotFound):
        res.grid("median")


def test_no_warning_on_a_clean_panel(panel):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sp.portfolio_sort(panel, "ret", "x", time="month", n=5, factors="mkt")
