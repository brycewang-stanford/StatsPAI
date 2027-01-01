"""``hausman``, ``mprobit``, ``oaxaca``, ``sqreg`` and ``xtunitroot`` lines.

Reference: Stata 18 and ``oaxaca`` 4.1.1 (SSC, run as a black box),
``_fixtures/_generate_stata_five_commands.do``. Every line runs through
``sp.stata`` on data without (gap 0) and with missing values (gap 1); for
``xtunitroot`` gap 1 is a panel in which one unit starts four periods late.
"""

import csv
import math
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIXTURES = Path(__file__).parent / "_fixtures"


def _reference():
    cases = {}
    with open(FIXTURES / "stata_five_commands_Stata.csv", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter=";"):
            cases.setdefault((int(row["gap"]), row["command"]), []).append(row)
    return cases


CASES = _reference()


def _keys(word, failed=False):
    return [
        k
        for k, rows in CASES.items()
        if k[1].startswith(word) and (rows[0]["term"] == "FAILED") == failed
    ]


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIXTURES / "stata_five_data.csv")


def _cross(data, gap):
    return data[(data["kind"] == "cs") & (data["gap"] == gap)].reset_index(drop=True)


def _panel(data, gap):
    out = data[data["kind"] == "pan"].reset_index(drop=True)
    return out[~((out["cl"] == 3) & (out["t"] < 1975))] if gap else out


def _run(code, frame):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.stata(code, data=frame)


@pytest.mark.parametrize("gap, command", _keys("mprobit"))
def test_mprobit(gap, command, data):
    """Stata's quadrature has 80 points except in the last command (default
    15). The estimates are within 1e-7, the standard errors within 6e-8."""
    # tighter stopping rules of Stata, which sp.stata does not read
    line = re.sub(r"(nr)?tolerance\(\S+\)", "", command)
    fit = _run(line, _cross(data, gap))
    rows = [r for r in CASES[gap, command] if ":o." not in r["term"]]
    assert sorted(r["term"] for r in rows) == sorted(fit.params.index)
    assert fit.data_info["nobs"] == int(rows[0]["n"])
    for r in rows:
        assert fit.params[r["term"]] == pytest.approx(float(r["b"]), rel=2e-7)
        assert fit.std_errors[r["term"]] == pytest.approx(float(r["se"]), rel=1e-7)


@pytest.mark.parametrize("gap, command", _keys("margins"))
def test_margins_after_mprobit(gap, command, data):
    line = command.rstrip(" ,")
    table = _run(f"mprobit m3 x1 x2\n{line}", _cross(data, gap))
    rows = CASES[gap, command]
    est = table["dy/dx" if "dydx" in line else "margin"].to_numpy()
    se = table["se"].to_numpy()
    assert len(est) == len(rows)
    np.testing.assert_allclose(est, [float(r["b"]) for r in rows], rtol=5e-7)
    np.testing.assert_allclose(se, [float(r["se"]) for r in rows], rtol=5e-7)


@pytest.mark.parametrize("gap, command", _keys("oaxaca"))
def test_oaxaca(gap, command, data):
    result = _run(command, _cross(data, gap))
    ref = {r["term"]: (float(r["b"]), float(r["se"])) for r in CASES[gap, command]}
    n = int(CASES[gap, command][0]["n"])
    assert result.group_stats["n_a"] + result.group_stats["n_b"] == n
    ours = {}
    means = result.group_means[["estimate", "se"]].to_numpy()
    for name, row in zip(("group_1", "group_2", "difference"), means):
        ours[f"overall:{name}"] = tuple(row)
    for name in (
        "explained", "unexplained", "endowments", "coefficients", "interaction"
    ):  # fmt: skip
        o = result.overall
        ours[f"overall:{name}"] = (o[name], o[f"{name}_se"])
    for row in result.detailed.itertuples():
        ours[f"explained:{row.variable}"] = (row.contribution, row.se)
    shared = [t for t in ref if t in ours]
    # all overall lines of Stata, and the explained part by regressor
    assert {t for t in ref if t.startswith(("overall", "explained"))} == set(shared)
    for term in shared:
        assert ours[term] == pytest.approx(ref[term], rel=1e-10), term


#: Stata's r() names of each test and where sp.panel_unitroot has them
_UNITROOT = {
    "llc": {"tds": "statistic", "p_tds": "p_value", "td": "t_delta",
            "delta": "delta", "se_delta": "se_delta", "sbar": "sbar",
            "Var_ep": "sigma_eps2", "mu_adj": "mu_adj", "sig_adj": "sigma_adj"},
    "ips": {"wtbar": "statistic", "p_wtbar": "p_value"},
    "fisher": {"P": "P", "p_P": "p_P", "Z": "Z", "p_Z": "p_Z", "Pm": "Pm",
               "p_Pm": "p_Pm", "df_L": "df_L"},
    "hadri": {"z": "statistic", "p": "p_value", "mu": "mu", "var": "var"},
}  # fmt: skip


@pytest.mark.parametrize(
    "gap, command", [k for k in _keys("xtunitroot") if k[1] != "xtunitroot ips y"]
)
def test_xtunitroot(gap, command, data):
    result = _run(f"xtset cl t\n{command}", _panel(data, gap))
    ref = {r["term"]: float(r["b"]) for r in CASES[gap, command]}
    test = command.split()[1]
    skip = set()
    if command == "xtunitroot llc y, trend lags(2)":
        # Stata's table of sigma* has .971 at 40 periods where the paper and
        # R plm have .871; with 37 periods it interpolates to .932, not .892
        skip = {"tds", "p_tds", "sig_adj"}
        mu, sigma = result.details["mu_adj"], ref["sig_adj"]
        d = result.details
        assert sigma == pytest.approx(0.906 + 0.4 * (0.971 - 0.906), rel=1e-12)
        assert d["sigma_adj"] == pytest.approx(0.906 + 0.4 * (0.871 - 0.906))
        stata = (result.statistic * d["sigma_adj"]) / sigma
        assert mu == pytest.approx(ref["mu_adj"], rel=1e-10)
        assert stata == pytest.approx(ref["tds"], rel=1e-9)
    for theirs, name in _UNITROOT[test].items():
        if theirs in skip:
            continue
        value = getattr(result, name, None)
        value = result.details[name] if value is None else value
        assert value == pytest.approx(ref[theirs], rel=1e-9, abs=1e-300), theirs
    if test == "fisher":
        # L*: Stata scales by 5N+3 where Choi (2001) and R plm have 5N+4
        n = result.n_units
        scale = math.sqrt((5 * n + 3) / (5 * n + 4))
        assert result.details["L"] * scale == pytest.approx(ref["L"], rel=1e-9)


@pytest.mark.parametrize("gap, command", _keys("xtunitroot", failed=True))
def test_xtunitroot_refuses_an_unbalanced_panel_as_stata(gap, command, data):
    with pytest.raises(ValueError, match="balanced"):
        _run(f"xtset cl t\n{command}", _panel(data, gap))


def test_ips_without_lags(data):
    """Stata prints Z-t-tilde-bar, which is not available; its r(zt) is the
    W-t-bar of lags(0)."""
    with pytest.raises(ValueError, match="lags"):
        _run("xtset cl t\nxtunitroot ips y", _panel(data, 0))
    ref = {r["term"]: float(r["b"]) for r in CASES[0, "xtunitroot ips y"]}
    fit = _run("xtset cl t\nxtunitroot ips y, lags(0)", _panel(data, 0))
    assert fit.statistic == pytest.approx(ref["zt"], rel=1e-9)
    assert fit.details["tbar"] == pytest.approx(ref["tbar"], rel=1e-9)


@pytest.mark.parametrize("gap, command", _keys("sqreg"))
def test_sqreg(gap, command, data):
    """Coefficients are exact; the draws of the bootstrap differ from Stata's,
    so its standard errors have their own test below."""
    frame = _cross(data, gap)
    fit = _run(command, frame)
    rows = CASES[gap, command]
    for r in rows:
        name = r["term"].replace("_cons", "Intercept")
        assert fit.params[name] == pytest.approx(float(r["b"]), rel=1e-6, abs=1e-8)
    assert len(fit.params) == len(rows)


@pytest.mark.parametrize("gap", [0, 1])
def test_sqreg_standard_errors(gap, data):
    """The reference is the mean of 15 Stata runs of 1,000 replications
    (``_generate_stata_sqreg_seeds.do``). One run is no reference: the one in
    stata_five_commands_Stata.csv is 9% below that mean for q25:_cons of gap 1.
    Our run has a fixed seed and a sampling error of 2-3%, so 10% is at least
    three standard deviations. Over 60 seeds the ratio of the two means is
    between 0.990 and 1.005 for all 18 standard errors."""
    runs = pd.read_csv(FIXTURES / "stata_sqreg_seeds_Stata.csv", sep=";")
    ref = runs[runs["gap"] == gap].groupby("term")["se"].agg(["mean", "size"])
    assert (ref["size"] == 15).all() and len(ref) == 9
    fit = sp.sqreg(
        _cross(data, gap),
        y="y",
        x=["x1", "x2"],
        quantiles=[0.25, 0.5, 0.75],
        reps=1000,
        seed=1,
    )
    for term, value in ref["mean"].items():
        name = term.replace("_cons", "Intercept")
        assert fit.std_errors[name] == pytest.approx(value, rel=0.10), term


@pytest.mark.parametrize("gap, command", _keys("hausman"))
def test_hausman(gap, command, data):
    frame = _cross(data, gap)
    frame["t2"] = frame.groupby("cl").cumcount() + 1
    out = _run(
        "xtset cl t2\nxtreg y x1 x2, fe\nestimates store fe\n"
        f"xtreg y x1 x2, re\nestimates store re\n{command}",
        frame,
    )
    ref = {r["term"]: float(r["b"]) for r in CASES[gap, command]}
    assert out["df"] == ref["df"]
    assert out["statistic"] == pytest.approx(ref["chi2"], rel=1e-6)
    assert out["pvalue"] == pytest.approx(ref["p"], rel=1e-6)
