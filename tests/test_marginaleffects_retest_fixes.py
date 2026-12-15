"""Marginal effects read changes, factor levels and scales from the fit.

Reported in December 2026: changes such as ``"sd"`` were computed from
``newdata``; the change size was ignored after limited-dependent-variable
models; mixed logit fits stayed on the link scale; factor contrasts used the
levels ``newdata`` happened to show; unknown factor changes were accepted;
``sp.poststratify`` dropped the group effects of ``sp.bayes_mixed``; and
``sp.margins`` after ``sp.mprobit`` failed with a misleading message.

Expected values are closed forms or differences of the model's own
predicted probabilities. Numbers quoted from Stata 18 are from the commands
named beside them, run on the data the fixtures simulate.
"""

import pickle

import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

import statspai as sp
from statspai.exceptions import MethodIncompatibility, StatsPAIWarning

CATS = ["a", "b", "c"]


@pytest.fixture(scope="module")
def data():
    r = np.random.default_rng(0)
    n = 600
    d = pd.DataFrame(
        {
            "x": r.normal(2, 1.2, n),
            "g": pd.Categorical(r.choice(CATS, n)),
            "s": np.repeat(np.arange(20), 30),
        }
    )
    eta = -1 + 0.5 * d.x + 0.6 * (d.g == "c") + np.repeat(np.linspace(-1, 1, 20), 30)
    d["y"] = (r.uniform(size=n) < 1 / (1 + np.exp(-eta))).astype(int)
    d["o"] = pd.cut(d.x + r.normal(size=n), [-9, 1, 3, 9], labels=False)
    return d


@pytest.fixture(scope="module")
def grid():
    """One row: x = 2 and the middle level of g."""
    return pd.DataFrame({"x": [2.0], "g": pd.Categorical(["b"], categories=CATS)})


@pytest.fixture(scope="module")
def logit(data):
    return sp.logit("y ~ x + C(g)", data=data)


@pytest.fixture(scope="module")
def oprobit(data):
    return sp.oprobit("o ~ x", data=data)


@pytest.fixture(scope="module")
def melogit(data):
    return sp.melogit(data, y="y", x_fixed=["x"], group="s")


def _logit_row(fit, x, level):
    """Design row in the fit's coefficient order."""
    value = {"Intercept": 1.0, "x": x, f"C(g)[T.{level}]": 1.0}
    return np.array([value.get(str(n), 0.0) for n in fit.params.index])


def _logit_contrast(fit, low, high):
    """``expit(high'b) - expit(low'b)`` and its delta-method standard error."""
    b, V = fit.params.to_numpy(), np.asarray(fit.data_info["var_cov"])
    p0, p1 = special.expit(low @ b), special.expit(high @ b)
    grad = p1 * (1 - p1) * high - p0 * (1 - p0) * low
    return p1 - p0, np.sqrt(grad @ V @ grad)


def _sample_values(x, change):
    return {
        "sd": (x.mean() - x.std() / 2, x.mean() + x.std() / 2),
        "2sd": (x.mean() - x.std(), x.mean() + x.std()),
        "iqr": tuple(np.quantile(x, [0.25, 0.75])),
        "minmax": (x.min(), x.max()),
    }[change]


# ---------------------------------------------- changes of a numeric variable


@pytest.mark.parametrize("change", ["sd", "2sd", "iqr", "minmax"])
def test_named_change_is_a_statistic_of_the_estimation_sample(
    data, grid, logit, change
):
    lo, hi = _sample_values(data.x, change)
    want = _logit_contrast(
        logit, _logit_row(logit, lo, "b"), _logit_row(logit, hi, "b")
    )
    got = sp.comparisons(logit, {"x": change}, newdata=grid).iloc[0]
    assert (got.estimate, got.std_error) == pytest.approx(want, rel=1e-9)


def test_named_change_skips_rows_the_fit_dropped(data, grid):
    d = data.assign(y=data.y.astype(float))
    d.loc[d.x > 3, "y"] = np.nan
    fit = sp.logit("y ~ x + C(g)", data=d)
    used = data.x[data.x <= 3]
    want = _logit_contrast(
        fit, _logit_row(fit, used.min(), "b"), _logit_row(fit, used.max(), "b")
    )
    got = sp.comparisons(fit, {"x": "minmax"}, newdata=grid).iloc[0]
    assert (got.estimate, got.std_error) == pytest.approx(want, rel=1e-9)


def test_named_change_without_the_frame_uses_the_stored_design(data, grid, logit):
    alone = pickle.loads(pickle.dumps(logit))
    want = sp.comparisons(logit, {"x": "sd"}, newdata=grid)
    got = sp.comparisons(alone, {"x": "sd"}, newdata=grid)
    assert got.estimate[0] == pytest.approx(want.estimate[0], rel=1e-9)


def test_named_change_is_refused_when_the_sample_is_gone(data, grid):
    alone = pickle.loads(pickle.dumps(sp.ologit("o ~ x", data=data)))
    with pytest.raises(MethodIncompatibility, match="estimation sample") as err:
        sp.comparisons(alone, {"x": "sd"}, newdata=grid)
    assert "(low, high)" in err.value.recovery_hint


def test_binary_on_one_arm_without_the_frame_is_read_from_the_stored_design(data):
    d = data.assign(t=(data.x > 2).astype(int))
    fit = pickle.loads(pickle.dumps(sp.logit("y ~ t", data=d)))
    got = sp.avg_comparisons(fit, "t", newdata=d[d.t == 1]).iloc[0]
    want = d.y[d.t == 1].mean() - d.y[d.t == 0].mean()  # saturated model
    assert got.contrast == "1 - 0"
    assert got.estimate == pytest.approx(want, abs=1e-8)


# ------------------------------------- limited-dependent-variable models


def test_change_size_after_oprobit_is_the_difference_of_predictions(data, oprobit):
    at = [
        sp.avg_predictions(oprobit, newdata=data.assign(x=data.x + a)).estimate
        for a in (0, 5)
    ]
    got = sp.avg_comparisons(oprobit, {"x": 5})
    assert got.estimate.to_numpy() == pytest.approx((at[1] - at[0]).to_numpy())


def test_pair_after_oprobit_has_the_closed_form_and_its_standard_error(oprobit):
    b, k = oprobit.params["x"], oprobit.params.filter(like="cut").iloc[0]
    names = list(oprobit.params.index)
    V = pd.DataFrame(oprobit.data_info["var_cov"], index=names, columns=names)
    cut = oprobit.params.filter(like="cut").index[0]
    V = V.loc[["x", cut], ["x", cut]].to_numpy()
    grad = np.array(
        [
            -10 * stats.norm.pdf(k - 10 * b),
            stats.norm.pdf(k - 10 * b) - stats.norm.pdf(k),
        ]
    )
    got = sp.avg_comparisons(oprobit, {"x": (0, 10)}).iloc[0]
    assert got.contrast == "10 - 0"
    assert got.estimate == pytest.approx(stats.norm.cdf(k - 10 * b) - stats.norm.cdf(k))
    assert got.std_error == pytest.approx(np.sqrt(grad @ V @ grad), rel=1e-6)


@pytest.mark.parametrize("change", ["sd", "iqr", "minmax"])
def test_named_change_after_mlogit_ignores_newdata(data, grid, change):
    fit = sp.mlogit("o ~ x + C(g)", data=data)
    lo, hi = _sample_values(data.x, change)
    want = (
        sp.predictions(fit, newdata=grid.assign(x=hi)).estimate
        - sp.predictions(fit, newdata=grid.assign(x=lo)).estimate
    )
    got = sp.comparisons(fit, {"x": change}, newdata=grid).estimate
    assert got.to_numpy() == pytest.approx(want.to_numpy(), rel=1e-9)


def test_factor_levels_after_mlogit_come_from_the_fit(data, grid):
    fit = sp.mlogit("o ~ x + C(g)", data=data)
    got = sp.comparisons(fit, "g", newdata=grid)
    assert list(dict.fromkeys(got.contrast)) == ["b - a", "c - a"]


def test_one_row_at_x_equal_one_is_not_a_binary_variable(data, oprobit):
    got = sp.comparisons(oprobit, "x", newdata=pd.DataFrame({"x": [1.0]}))
    b, k = oprobit.params["x"], oprobit.params.filter(like="cut").iloc[0]
    want = stats.norm.cdf(k - 2 * b) - stats.norm.cdf(k - b)
    assert got.estimate[0] == pytest.approx(want)


def test_level_unknown_to_an_ordered_fit_is_refused(data, grid):
    fit = sp.ologit("o ~ x + C(g)", data=data)
    with pytest.raises(MethodIncompatibility, match="not fitted on"):
        sp.predictions(fit, newdata=grid.assign(g="z"))


def test_unknown_change_after_oprobit_is_refused(oprobit):
    with pytest.raises(MethodIncompatibility, match="the change for 'x'"):
        sp.avg_comparisons(oprobit, {"x": "no such"})


# ------------------------------------------------------------------ factors


def test_factor_contrasts_on_a_grid_use_the_levels_of_the_fit(grid, logit):
    got = sp.comparisons(logit, "g", newdata=grid)
    want = [
        _logit_contrast(logit, _logit_row(logit, 2.0, "a"), _logit_row(logit, 2.0, v))
        for v in ("b", "c")
    ]
    assert got.contrast.tolist() == ["b - a", "c - a"]
    assert got[["estimate", "std_error"]].to_numpy() == pytest.approx(np.array(want))


def test_factor_contrasts_without_the_frame_use_the_recorded_levels(grid, logit):
    alone = pickle.loads(pickle.dumps(logit))
    got = sp.comparisons(alone, "g", newdata=grid)
    assert got.contrast.tolist() == ["b - a", "c - a"]


def test_counterfactual_predictions_on_a_grid_cover_every_level(grid, logit):
    got = sp.avg_predictions(logit, variables="g", newdata=grid)
    b = logit.params.to_numpy()
    want = [special.expit(_logit_row(logit, 2.0, v) @ b) for v in CATS]
    assert got.g.tolist() == CATS
    assert got.estimate.to_numpy() == pytest.approx(want)


@pytest.mark.parametrize(
    "change, pairs",
    [
        ("reference", ["b-a", "c-a"]),
        ("sequential", ["b-a", "c-b"]),
        ("pairwise", ["b-a", "c-a", "c-b"]),
        ("minmax", ["c-a"]),
        ("revreference", ["a-b", "a-c"]),
        ("revsequential", ["a-b", "b-c"]),
        ("revpairwise", ["a-b", "a-c", "b-c"]),
        (("b", "c"), ["c-b"]),
        (("c", "b"), ["b-c"]),
    ],
)
def test_factor_change_is_the_difference_of_the_named_levels(logit, change, pairs):
    mean = sp.avg_predictions(logit, variables="g").set_index("g").estimate
    got = sp.avg_comparisons(logit, {"g": change})
    assert got.contrast.tolist() == [p.replace("-", " - ") for p in pairs]
    want = [mean[p[0]] - mean[p[2]] for p in pairs]
    assert got.estimate.to_numpy() == pytest.approx(want)


@pytest.mark.parametrize("change", ["no such", 5, ("b", "z"), ("a", "b", "c")])
def test_unknown_factor_change_is_refused(logit, change):
    with pytest.raises(MethodIncompatibility, match="'g'"):
        sp.avg_comparisons(logit, {"g": change})


def test_slopes_refuse_a_change_size(logit):
    with pytest.raises(MethodIncompatibility, match="names only") as err:
        sp.avg_slopes(logit, {"x": 5})
    assert "avg_comparisons" in err.value.recovery_hint


# ------------------------------------------------ generalised linear mixed


def test_melogit_prediction_is_a_probability_with_its_delta_method_se(data, melogit):
    X = np.column_stack([np.ones(len(data)), data.x])
    p = special.expit(X @ melogit.params.to_numpy())
    V = melogit.vcov().to_numpy()
    se = p * (1 - p) * np.sqrt(np.einsum("ij,jk,ik->i", X, V, X))
    got = sp.predictions(melogit)
    assert got.estimate.to_numpy() == pytest.approx(p)
    assert got.std_error.to_numpy() == pytest.approx(se)


def test_melogit_predictions_equal_its_own_predict_at_zero_effects(data, melogit):
    want = melogit.predict(data, include_random=False)
    assert sp.predictions(melogit).estimate.to_numpy() == pytest.approx(want.to_numpy())


def test_melogit_comparison_is_the_difference_of_mean_probabilities(data, melogit):
    b0, b = melogit.params["_cons"], melogit.params["x"]
    want = np.mean(
        special.expit(b0 + b * (data.x + 1)) - special.expit(b0 + b * data.x)
    )
    assert sp.avg_comparisons(melogit, "x").estimate[0] == pytest.approx(want)


@pytest.mark.parametrize(
    "call, estimate, se",
    [
        # melogit y x || s:, intmethod(laplace)
        # margins, predict(mu fixedonly)
        (lambda m, d: sp.avg_predictions(m), 0.5480143, 0.0408031),
        # margins, dydx(x) predict(mu fixedonly)
        (lambda m, d: sp.avg_slopes(m, "x"), 0.1183465, 0.0160305),
    ],
)
def test_melogit_matches_stata_fixedonly(data, melogit, call, estimate, se):
    got = call(melogit, data).iloc[0]
    assert got.estimate == pytest.approx(estimate, abs=2e-7)
    assert got.std_error == pytest.approx(se, abs=2e-7)


def test_margins_after_melogit_is_the_average_slope_of_the_probability(data, melogit):
    got = sp.margins(melogit, data=data, variables=["x"]).iloc[0]
    want = sp.avg_slopes(melogit, "x").iloc[0]
    assert (got["dy/dx"], got["se"]) == pytest.approx((want.estimate, want.std_error))


def test_melogit_link_scale_is_still_the_linear_prediction(data, melogit):
    got = sp.predictions(melogit, type="link").estimate.to_numpy()
    want = melogit.params["_cons"] + melogit.params["x"] * data.x
    assert got == pytest.approx(want.to_numpy())


def test_table_after_melogit_says_the_random_effects_are_zero(melogit):
    assert "fixed part" in sp.avg_predictions(melogit).attrs["random_effects"]


def test_probit_link_mixed_model_predicts_with_the_normal_cdf(data):
    fit = sp.meglm(
        data, y="y", x_fixed=["x"], group="s", family="binomial", link="probit"
    )
    want = stats.norm.cdf(fit.params["_cons"] + fit.params["x"] * data.x).mean()
    assert sp.avg_predictions(fit).estimate[0] == pytest.approx(want)


def test_mepoisson_prediction_includes_the_offset(data):
    r = np.random.default_rng(4)
    d = data.assign(lo=np.log(r.uniform(1, 5, len(data))))
    u = np.repeat(r.normal(0, 0.5, 20), 30)
    d["n"] = r.poisson(np.exp(0.2 * d.x + d.lo + u))
    fit = sp.mepoisson(d, y="n", x_fixed=["x"], group="s", offset="lo")
    want = np.exp(fit.params["_cons"] + fit.params["x"] * d.x + d.lo).mean()
    assert sp.avg_predictions(fit).estimate[0] == pytest.approx(want)


def test_melogit_averages_over_its_own_estimation_sample(data):
    d = data.assign(y=data.y.astype(float), s=data.s.astype(float))
    d.loc[:20, "y"] = np.nan
    d.loc[100:110, "s"] = np.nan
    fit = sp.melogit(d, y="y", x_fixed=["x"], group="s")
    used = d.dropna(subset=["y", "s"]).x
    want = special.expit(fit.params["_cons"] + fit.params["x"] * used).mean()
    assert fit.n_obs == len(used)
    assert sp.avg_predictions(fit).estimate[0] == pytest.approx(want)


def test_ordered_mixed_model_is_refused(data):
    fit = sp.meologit(data.assign(o=data.o + 1), y="o", x_fixed=["x"], group="s")
    with pytest.raises(MethodIncompatibility, match="one probability per category"):
        sp.avg_slopes(fit, "x")


def test_melogit_reaches_the_frame_it_was_fitted_on(data, melogit):
    want = sp.avg_comparisons(melogit, "x", newdata=data)
    got = sp.avg_comparisons(melogit, "x")
    assert got.estimate[0] == pytest.approx(want.estimate[0], rel=1e-12)


# ------------------------------------------------------------- poststratify


@pytest.fixture(scope="module")
def bayes_mixed(data):
    return sp.bayes_mixed(
        "y ~ x", data, group="s", family="logit", draws=300, burnin=200, seed=1
    )


@pytest.fixture(scope="module")
def cells():
    return pd.DataFrame({"s": [0, 19], "x": [2.0, 2.0], "N": [1, 3]})


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_poststratify_adds_the_group_effects(bayes_mixed, cells):
    """MRP draw by draw: the group effects enter every cell prediction."""
    table = sp.poststratify(bayes_mixed, cells, by="s").table
    d = bayes_mixed.draws
    codes = bayes_mixed.random_effects.index.get_indexer(cells["s"])
    eta = (d["Intercept"] + 2.0 * d["x"]).to_numpy()[:, None] + (
        bayes_mixed.random_draws[:, codes, 0]
    )
    p = 1 / (1 + np.exp(-eta))
    want = [*p.mean(axis=0), (p @ np.array([1, 3]) / 4).mean()]
    got = [table.loc["s=0", "estimate"], table.loc["s=19", "estimate"]]
    got.append(table.loc["overall", "estimate"])
    np.testing.assert_allclose(got, want, rtol=1e-12)
    with pytest.raises(MethodIncompatibility, match="not in the estimation"):
        sp.poststratify(bayes_mixed, cells.assign(s=[0, 999]))


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_poststratify_says_when_group_effects_are_held_at_zero(bayes_mixed, cells):
    with pytest.warns(StatsPAIWarning, match="random effects of zero"):
        sp.poststratify(bayes_mixed, cells.drop(columns="s"))


def test_poststratify_after_melogit_keeps_the_group_effects(melogit, cells):
    eta = melogit.params["_cons"] + 2 * melogit.params["x"]
    u = [float(melogit.blups[s][0]) for s in (0, 19)]
    p = special.expit(eta + np.array(u))
    got = sp.poststratify(melogit, cells, by="s").table.estimate
    assert got.to_numpy() == pytest.approx([p @ [0.25, 0.75], *p])


# ----------------------------------------------------------------- mprobit


@pytest.fixture(scope="module")
def choice():
    r = np.random.default_rng(3)
    n, alts = 400, ["air", "bus", "car", "train"]
    d = pd.DataFrame(
        {
            "case": np.repeat(np.arange(n), 4),
            "mode": np.tile(alts, n),
            "cost": r.normal(size=4 * n).round(3),
            "income": np.repeat(r.normal(size=n).round(3), 4),
        }
    )
    g = d["mode"].map({"air": 0.5, "bus": -0.2, "car": 0.3, "train": 0})
    u = -0.8 * d.cost + d.income * g + r.normal(size=4 * n)
    d["choice"] = (u == u.groupby(d.case).transform("max")).astype(int)
    return d


def _mprobit(d, **kw):
    return sp.mprobit(
        d,
        "choice",
        x=["cost"],
        case_vars=["income"],
        chid="case",
        alt="mode",
        base="train",
        **kw,
    )


@pytest.fixture(scope="module")
def mprobit(choice):
    return _mprobit(choice, correlation="independent", stddev="homoskedastic")


def test_mprobit_margins_match_stata(choice, mprobit):
    """``cmmprobit choice cost, casevars(income) basealternative(train)
    correlation(independent) stddev(homoskedastic) intpoints(5000)`` and
    ``margins``; Stata simulates the probabilities, hence 2e-6."""
    cost = sp.margins(mprobit, data=choice, variables=["cost"])
    cost = cost.set_index(["outcome", "alternative"])[["dy/dx", "se"]]
    income = sp.margins(mprobit, data=choice, variables=["income"])
    income = income.set_index("outcome")[["dy/dx", "se"]]
    level = sp.margins_at(mprobit, data=choice, at={}).set_index("outcome")
    got = np.array(
        [
            cost.loc[("air", "air")],
            cost.loc[("car", "bus")],
            cost.loc[("train", "train")],
            income.loc["bus"],
            income.loc["train"],
            level.loc["air", ["margin", "se"]],
        ],
        dtype=float,
    )
    stata = np.array(
        [
            [-0.1627472, 0.0098243],
            [0.0460494, 0.0043045],
            [-0.1675186, 0.0100002],
            [-0.0983825, 0.0171093],
            [-0.0355529, 0.0177366],
            [0.2586870, 0.0189198],
        ]
    )
    assert got == pytest.approx(stata, abs=2e-6)


def test_mprobit_slope_is_the_derivative_of_its_probabilities(choice, mprobit):
    h = 1e-3

    def mean(step):
        moved = choice.cost + step * (choice["mode"] == "bus")
        return mprobit.predict(choice.assign(cost=moved)).mean()

    want = (mean(h) - mean(-h)) / (2 * h)
    got = sp.margins(mprobit, data=choice, variables=["cost"])
    got = got[got.alternative == "bus"].set_index("outcome")["dy/dx"]
    assert got.to_numpy() == pytest.approx(want[got.index].to_numpy(), abs=1e-7)


def test_mprobit_standard_error_counts_the_covariance_parameters(choice):
    fit = _mprobit(choice[choice["mode"] != "car"].pipe(_with_a_choice))
    b, V = fit.params, np.asarray(fit.data_info["var_cov"])

    def slope(theta):
        lo, hi = (
            fit.predict(
                choice[choice["mode"] != "car"]
                .pipe(_with_a_choice)
                .pipe(lambda d: d.assign(cost=d.cost + s * (d["mode"] == "air"))),
                params=theta,
            )["air"].mean()
            for s in (-1e-2, 1e-2)
        )
        return (hi - lo) / 2e-2

    grad = []
    for j in range(b.size):
        up, down = b.copy(), b.copy()
        up.iloc[j] += 1e-3
        down.iloc[j] -= 1e-3
        grad.append((slope(up) - slope(down)) / 2e-3)
    got = sp.margins(fit, variables=["cost"]).iloc[0]
    assert (got.outcome, got.alternative) == ("air", "air")
    assert got.se == pytest.approx(np.sqrt(grad @ V @ grad), rel=1e-4)


def _with_a_choice(d):
    """Cases that still hold their chosen alternative."""
    return d[d.groupby("case").choice.transform("sum") == 1]


def test_index_functions_after_mprobit_point_to_margins(choice, mprobit):
    with pytest.raises(MethodIncompatibility, match="choice model") as err:
        sp.avg_slopes(mprobit, newdata=choice)
    assert "sp.margins(" in err.value.recovery_hint


def test_mprobit_margins_refuse_an_unknown_variable(choice, mprobit):
    with pytest.raises(MethodIncompatibility, match="neither alternative-specific"):
        sp.margins(mprobit, data=choice, variables=["time"])
