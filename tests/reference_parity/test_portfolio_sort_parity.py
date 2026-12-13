"""sp.assign_portfolios / sp.portfolio_sort against R and Stata.

One committed synthetic panel (60 months, 80 to 121 stocks), three frozen
references:

* R ``tidyfinance`` 1.0.0: portfolio returns of one-way, independent and
  dependent sorts, NYSE breakpoints, equal and value weights; ``sandwich``
  for Newey-West standard errors.
* Stata 18 ``xtile`` (official) for the assignment of every row and
  ``newey`` for means, alphas, standard errors and p-values.
* Stata ``portfolio`` (st0697) for complete tables.

Generators: ``_fixtures/_generate_portfolio_sort_*``.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
EXACT = 1e-10  # same arithmetic on the same bytes; observed below 1e-13


@pytest.fixture(scope="module")
def panel():
    return pd.read_csv(FIX / "portfolio_sort_data.csv")


@pytest.fixture(scope="module")
def r_ref():
    return json.loads((FIX / "portfolio_sort_R.json").read_text(encoding="utf-8"))


def _numbers(values):
    return np.array([np.nan if v in (None, "NA") else v for v in values], float)


def _sort(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return sp.portfolio_sort(*args, **kwargs)


R_RUNS = {
    "uni": dict(by="signal", n=10),
    "uni_nyse": dict(by="signal", n=10, breakpoint_sample="exchcd == 1"),
    "uni_cuts": dict(by="signal", cuts=(30, 70)),
    "uni_ties": dict(by="price", n=5),
    "indep": dict(by="signal", n=5, control="size", control_n=2),
    "dep": dict(by="signal", n=5, control="size", control_sort="dependent"),
}


@pytest.mark.parametrize("run", R_RUNS)
@pytest.mark.parametrize("weights", [None, "size"])
def test_portfolio_returns_match_tidyfinance(panel, r_ref, run, weights):
    kwargs = dict(R_RUNS[run])
    res = _sort(
        panel,
        "ret",
        kwargs.pop("by"),
        time="month",
        ties="upper",
        weights=weights,
        **kwargs,
    )
    returns = res.returns["average"] if "control" in kwargs else res.returns
    ours = returns.drop(columns="high-low").to_numpy().T.ravel()
    theirs = _numbers(r_ref[run]["ew" if weights is None else "vw"])
    # missing in the same cells (an empty portfolio of the coarse variable)
    np.testing.assert_allclose(ours, theirs, rtol=0, atol=EXACT)


def test_tidyfinance_default_breakpoints_miss_an_observation(panel, r_ref):
    """The package's own breakpoints differ only through rounding.

    ``stats::quantile`` interpolates at ``1 + (n - 1) p`` in floating point.
    When that is a whole number the breakpoint is an observation, and the
    rounded one can exceed it, which moves the stock one portfolio down.
    """
    res = _sort(panel, "ret", "signal", time="month", n=10, ties="upper")
    ours = res.returns.drop(columns="high-low").to_numpy()
    raw = _numbers(r_ref["uni_raw"]["ew"]).reshape(10, 60).T
    sizes = panel.groupby("month").size().to_numpy()
    on_observation = np.array(
        [any((m - 1) * i % 10 == 0 for i in range(1, 10)) for m in sizes]
    )
    assert 0 < on_observation.sum() < 60
    np.testing.assert_allclose(
        ours[~on_observation], raw[~on_observation], rtol=0, atol=EXACT
    )
    # rebuild R's quantile(type = 7) and its assignment; every cell follows
    probs = np.linspace(0, 1, 11)
    rebuilt = np.empty_like(raw)
    for i, (_, month) in enumerate(panel.groupby("month")):
        x = month["signal"].to_numpy()
        v = np.sort(x)
        at = (len(v) - 1) * probs
        lo = np.floor(1 + at).astype(int) - 1
        h = (1 + at) - np.floor(1 + at)
        hi = np.minimum(lo + 1, len(v) - 1)
        cuts = np.where(h > 0, (1 - h) * v[lo] + h * v[hi], v[lo])
        group = 1 + np.searchsorted(cuts[1:-1], x, side="right")
        rebuilt[i] = month["ret"].groupby(group).mean().to_numpy()
    np.testing.assert_allclose(rebuilt, raw, rtol=0, atol=EXACT)


def test_ties_lower_matches_base_r(panel, r_ref):
    got = sp.assign_portfolios(panel, "price", time="month", n=5)["portfolio"]
    assert got.astype(int).tolist() == r_ref["cut_lower"]


@pytest.mark.parametrize("weights, lags", [("ew", 0), ("ew", 6), ("vw", 6)])
def test_newey_west_matches_sandwich(panel, r_ref, weights, lags):
    ref = r_ref[f"nw_{weights}_lag{lags}"]
    res = _sort(
        panel,
        "ret",
        "signal",
        time="month",
        n=10,
        ties="upper",
        weights=None if weights == "ew" else "size",
        factors=["mkt", "smb"],
        lags=lags,
    )
    row = res.table.loc["high-low"]
    ours = [row["mean"], row["se"], row["alpha"], row["alpha_se"]]
    theirs = [ref["mean"], ref["se"], ref["coef"][0], ref["coef_se"][0]]
    np.testing.assert_allclose(ours, theirs, rtol=EXACT)
    np.testing.assert_allclose(
        res.loadings.loc["high-low"], ref["coef"][1:], rtol=EXACT
    )


@pytest.mark.parametrize("var, short", [("signal", "q"), ("price", "p")])
@pytest.mark.parametrize("n", [3, 5, 7, 10])
def test_assignment_matches_xtile(panel, var, short, n):
    groups = pd.read_csv(FIX / "portfolio_sort_Stata_groups.csv")
    ref = panel[["id", "month"]].merge(groups, on=["id", "month"])[f"{short}{n}"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        got = sp.assign_portfolios(panel, var, time="month", n=n, method="stata")
    assert (got["portfolio"].astype(int).to_numpy() == ref.to_numpy()).all()


@pytest.mark.parametrize("weights", ["ew", "vw"])
def test_tests_match_stata_newey(panel, weights):
    ref = pd.read_csv(FIX / "portfolio_sort_Stata.csv").set_index("quantity")["value"]
    res = sp.portfolio_sort(
        panel,
        "ret",
        "signal",
        time="month",
        method="stata",
        weights=None if weights == "ew" else "size",
        factors=["mkt", "smb"],
        lags=6,
    )
    for label, name in ((1, "r1"), (5, "r5"), ("high-low", "hl")):
        row = res.table.loc[label]
        ours = [row["mean"], row["se"], row["pvalue"], row["alpha"], row["alpha_se"]]
        ours.append(res.loadings.loc[label, "mkt"])
        keys = ["mean", "se", "p", "alpha", "alpha_se", "b_mkt"]
        theirs = [ref[f"{weights}_{name}_{key}"] for key in keys]
        np.testing.assert_allclose(ours, theirs, rtol=EXACT)


@pytest.mark.parametrize(
    "run, kwargs",
    [
        ("uni_ew", dict(n=10)),
        ("uni_vw_alpha", dict(n=10, weights="size", factors=["mkt", "smb"])),
        ("dep_ew", dict(n=5, control="size", control_sort="dependent")),
        ("ind_ew", dict(n=5, control="size", control_n=2)),
    ],
)
def test_tables_match_stata_portfolio(panel, run, kwargs):
    raw = pd.read_csv(FIX / "portfolio_sort_st0697.csv").query("run == @run")
    ref = raw.pivot(index="row", columns="col", values="value").to_numpy()
    res = sp.portfolio_sort(
        panel, "ret", "signal", time="month", method="stata", lags=6, **kwargs
    )
    stats = ("alpha", "alpha_tstat", "alpha_pvalue")
    if "factors" not in kwargs:
        stats = ("mean", "tstat", "pvalue")
    value, tstat, pvalue = (res.grid(s) for s in stats)
    groups = [g for g in value.index if g not in ("average", "high-low")]
    ours = np.vstack(
        [
            value.loc[groups].to_numpy().T,
            tstat.loc[groups, "high-low"].to_numpy(),
            pvalue.loc[groups, "high-low"].to_numpy(),
        ]
    ).astype(float)
    assert ours.shape == ref.shape
    # the command keeps portfolio returns as it stores them; 1e-6 relative
    np.testing.assert_allclose(ours, ref, rtol=1e-6)
