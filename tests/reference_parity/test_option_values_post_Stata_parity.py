"""Option values of the post-estimation functions against Stata 18 MP
(``_fixtures/_generate_option_values_post_Stata.do``, spost13 for mlogtest)
and marginaleffects 0.32.0 (``_generate_option_values_post_R.R``)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
STATA = pd.read_csv(FIX / "option_values_post_Stata.csv", sep="|", encoding="utf-8")
GRIDS = json.loads((FIX / "option_values_post_R.json").read_text(encoding="utf-8"))


def _ref(tag):
    out = STATA[STATA["tag"] == tag].set_index("term")[["est", "se"]].astype(float)
    assert len(out), tag
    return out


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "option_values_post_data.csv")


# -- margins(predict=) ------------------------------------------------------


@pytest.mark.parametrize("tag", ["heckman_xbsel", "heckprobit_xbsel", "heckprobit_xb"])
def test_selection_and_outcome_index(data, tag):
    model, predict = tag.split("_")
    x, z = ["x1", "x2", "g2", "g3"], ["z", "x1"]
    if model == "heckman":
        fit = sp.heckman(data, y="yh", x=x, select="s", z=z, method="ml")
    else:
        fit = sp.heckprobit(data, y="ybh", x=x, select="s", z=z)
    got = sp.margins(fit, data=data, predict=predict).set_index("variable")
    ref = _ref(tag)
    # an index does not depend on the regressors of the other equation
    np.testing.assert_allclose(got.loc[ref.index, "dy/dx"], ref["est"], 1e-6, 1e-12)
    np.testing.assert_allclose(got.loc[ref.index, "se"], ref["se"], 1e-6, 1e-10)


@pytest.mark.parametrize("model", ["zip", "zinb"])
def test_mean_of_the_count_part(model):
    d = pd.read_csv(FIX / "ldv_margins_counts.csv")
    f = {"zip": sp.zip_model, "zinb": sp.zinb}[model]
    fit = f("y ~ x + C(f) + C(g)", data=d, inflate=["z"])
    level = sp.margins_at(fit, data=d, at={}, predict="count")
    ref = _ref(f"{model}_count")
    np.testing.assert_allclose(level[["margin", "se"]], ref, rtol=1e-6)
    slope = sp.margins(fit, data=d, variables=["x"], predict="count")
    ref = _ref(f"{model}_count_dx")
    np.testing.assert_allclose(slope[["dy/dx", "se"]], ref, rtol=1e-6)


# -- contrast(method=, reference=, interaction=) ----------------------------


@pytest.fixture(scope="module")
def two_factors(data):
    return sp.logit("yb ~ C(g) * C(h) + x1", data=data)


@pytest.mark.parametrize(
    "tag, options",
    [
        *((f"{op}_g", {"method": op}) for op in ("r", "a", "ar", "g", "gw", "p")),
        ("r_r", {"method": "r", "interaction": "h"}),
        ("a_r", {"method": "a", "interaction": "r.h"}),
        ("ar_a", {"method": "ar", "interaction": "a.h"}),
        ("g_gw", {"method": "g", "interaction": "gw.h"}),
        ("r_p", {"method": "r", "interaction": "p.h"}),
        ("rb3_r", {"method": "r", "reference": 3, "interaction": "r.h"}),
    ],
)
def test_contrasts(data, two_factors, tag, options):
    got = sp.contrast(two_factors, data, "g", **options)
    np.testing.assert_allclose(got[["contrast", "se"]], _ref(tag), rtol=1e-6)


# -- mlogtest(sets=) --------------------------------------------------------


def test_joint_tests_of_sets(data):
    fit = sp.mlogit("ym ~ x1 + x2 + g2 + g3", data=data)
    sets = {"set_1": ["x1", "x2"], "set_2": ["g2", "g3"]}
    for test in ("wald", "lr"):
        got = sp.mlogtest(fit, test, sets=sets).tidy().set_index("term")
        ref = _ref(f"mlog_{test}")  # here "se" is the degrees of freedom
        np.testing.assert_allclose(got.loc[ref.index, "chi2"], ref["est"], rtol=1e-6)
        assert got.loc[ref.index, "df"].tolist() == ref["se"].tolist()
    tight = _ref("mlog_lrtight")["est"].to_numpy()
    np.testing.assert_allclose(got.loc[list(sets), "chi2"], tight, rtol=1e-9)


# -- mchange(amount=, predict=) ---------------------------------------------


@pytest.mark.parametrize("predict", ["mean time", "median time"])
def test_changes_of_a_survival_time(predict):
    d = pd.read_csv(FIX / "ldv_margins_durations.csv")
    fit = sp.survreg("t ~ x + C(f)", d, event="died", dist="weibull", metric="aft")
    for amount in ("one", "sd", "binary", "marginal"):
        got = sp.mchange(fit, "x", amount, predict=predict).table
        ref = _ref(f"{predict[:4]}_{amount}")
        np.testing.assert_allclose(got[["estimate", "std_error"]], ref, rtol=1e-6)


# -- datagrid(FUN=, FUN_factor=, FUN_logical=, FUN_other=) --------------------


def _toy():
    days = pd.to_timedelta([4, 0, 1, 1, 9, 30], unit="D")
    return pd.DataFrame(
        {
            "num": [1.5, 2.5, 3.5, 10, 11, 12.25],
            "dbl": [3.5, 4, 4, 5, 5, 9],
            "lgl": [True, False, True, True, False, False],
            "fac": pd.Categorical(list("zyzyyx"), categories=list("zyx")),
            "day": pd.Timestamp("2020-01-01") + days,
        }
    )


@pytest.mark.parametrize("name", sorted(GRIDS["fun"]))
def test_grid_of_one_summary(name):
    got = sp.datagrid(newdata=_toy()[["num", "dbl"]], FUN=name)
    ref = pd.DataFrame(GRIDS["fun"][name])
    np.testing.assert_allclose(got, ref, rtol=1e-12)


@pytest.mark.parametrize(
    "kind, summary", [("factor", "unique"), ("logical", "unique"), ("other", "min")]
)
def test_grid_of_one_type(kind, summary):
    got = sp.datagrid(newdata=_toy(), **{f"FUN_{kind}": summary})
    ref = pd.DataFrame(GRIDS["types"][kind])
    assert got.columns.tolist() == ref.columns.tolist()
    # An unnamed date is held at its mode here and at its mean in R.
    names = ["num", "dbl", "lgl", "fac"] + (["day"] if kind == "other" else [])
    for c in names:
        if c in ("num", "dbl"):
            np.testing.assert_allclose(got[c], ref[c], rtol=1e-12)
        else:
            assert got[c].astype(str).tolist() == ref[c].astype(str).tolist()


# -- profile_ci(parm=), countfit(models=) -------------------------------------


def test_selected_coefficients_and_models(data):
    """The complete tables are compared with R and Stata elsewhere."""
    fit = sp.logit("yb ~ x1 + x2 + g2", data=data)
    full = sp.profile_ci(fit)
    for parm in ("x2", ["g2", "x1"]):
        some = sp.profile_ci(fit, parm=parm)
        rows = [parm] if isinstance(parm, str) else parm
        assert sorted(some.index) == sorted(rows)
        np.testing.assert_allclose(some.loc[rows], full.loc[rows], rtol=1e-12)
    d = pd.read_csv(FIX / "ldv_margins_counts.csv")
    every = sp.countfit("y ~ x", data=d, inflate=["z"]).fit
    some = sp.countfit("y ~ x", data=d, inflate=["z"], models=["nbreg", "zinb"]).fit
    assert sorted(some.index) == ["nbreg", "zinb"]
    np.testing.assert_allclose(some["bic"], every.loc[some.index, "bic"], rtol=1e-12)
