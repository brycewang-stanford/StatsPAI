"""Options of the decompositions, ``countfit``, ``dose_response``, ``ctree``,
``standardize_coefs`` and ``kdensity`` that no comparison had used, against R.

Reference values: ``_fixtures/_generate_opt27_post.R`` (ddecompose, dineq,
pscl, MASS, partykit, ivreg, ks; the parts marked "composed" there are built
from ``lm`` and ``dnorm``).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

HERE = Path(__file__).parent / "_fixtures"
R = json.loads((HERE / "opt27_post_R.json").read_text(encoding="utf-8"))
X = ["educ", "exper", "tenure"]


def close(got, want, rtol=1e-9, atol=0.0):
    np.testing.assert_allclose(
        np.asarray(got, dtype=float), np.asarray(want, dtype=float), rtol, atol
    )


def read(name):
    return pd.read_csv(HERE / name)


@pytest.fixture(scope="module")
def wage():
    d = read("dq_wage.csv")
    return d.assign(w=(0.5 + d["educ"] / 10).round(3))


# -- decompositions -----------------------------------------------------------
@pytest.mark.parametrize("reference", [0, 1])
def test_dfl_quantile_grid_with_weights(wage, reference):
    r = sp.dfl_decompose(
        wage,
        "log_wage",
        "female",
        X,
        stat="quantile",
        quantile_grid=[0.15, 0.5, 0.85],
        weights="w",
        reference=reference,
        trim=0.0,
        stat_convention="hmisc",
        inference="none",
    )
    # ddecompose subtracts the other way round and names the reference by the
    # group that is reweighted; its logit stops at glm's default 1e-8
    grid, want = r.quantile_grid, R["dfl"][f"ref{1 - reference}"]
    for name in ("gap", "composition", "structure"):
        close(-grid[name], want[name], 1e-7)
    middle = grid[grid["tau"] == 0.5].iloc[0]
    close([r.gap, r.composition], middle[["gap", "composition"]], 1e-13, 1e-15)


@pytest.mark.parametrize("reference", [0, 1])
@pytest.mark.parametrize("key", ["q10", "q50", "q90", "iqr"])
def test_own_quantile_rule(wage, key, reference):
    """``quantile_convention="statspai"``, the former default: no program has
    this rule, so its RIF is composed in R from ``quantile(type = 4)``,
    ``cov.wt`` and ``dnorm`` and the regressions are those of ``lm``."""
    stat = "iqr" if key == "iqr" else "quantile"
    tau = 0.5 if key == "iqr" else int(key[1:]) / 100
    kw = dict(reference=reference, quantile_convention="statspai", tau=tau)
    want = R["own_rule"]["rif"][key]
    r = sp.rif_decomposition(
        "log_wage ~ " + " + ".join(X), wage, "female", statistic=stat, **kw
    )
    close([r.total_diff, r.explained], [want["total"], want[f"ref{reference}"]], 1e-8)
    f = sp.ffl_decompose(
        wage,
        "log_wage",
        "female",
        X,
        stat=stat,
        weights="w",
        trim=0.0,
        inference="none",
        **kw,
    )
    got = [f.composition, f.structure, f.spec_error, f.reweight_error]
    close(got, R["own_rule"]["ffl"][key][f"ref{reference}"], 1e-7, 1e-10)


@pytest.mark.parametrize("index", ["theil_t", "theil_l", "gini"])
def test_shapley_inequality_with_weights(wage, index):
    r = sp.shapley_inequality(
        wage, "wage", X, index=index, weights="w", gini="population"
    )
    close(r.shapley.set_index("variable").loc[X, "contribution"], R["shapley"][index])


def test_oaxaca_without_detail_is_the_same_decomposition(wage):
    a, b = (sp.oaxaca(wage, "log_wage", "female", X, detail=k) for k in (True, False))
    assert b.detailed.empty and len(a.detailed) == len(X)
    assert a.overall == b.overall


BOOT = {
    "dfl_decompose": ("gap", "composition", "structure"),
    "ffl_decompose": ("gap", "composition", "structure", "spec_error"),
    "gap_closing": ("observed_gap", "counterfactual_gap", "closed_gap"),
}


@pytest.mark.parametrize("name", sorted(BOOT))
def test_bootstrap_draws_are_refits_within_groups(wage, name):
    """Resampled within each group, whole rows; the variance is that of the
    refits and the limits are their percentiles."""
    d = wage.groupby("female").head(60).sample(frac=1, random_state=1)
    run, args = getattr(sp, name), ("log_wage", "female", ["educ", "tenure"])
    got = run(d, *args, inference="bootstrap", n_boot=12, seed=4, alpha=0.2)
    d = d.reset_index(drop=True)
    rows = [np.flatnonzero(d["female"] == g) for g in (0, 1)]
    rng, draws = np.random.default_rng(4), []
    for _ in range(12):
        take = np.concatenate([rng.choice(i, size=len(i), replace=True) for i in rows])
        fit = run(d.iloc[take].reset_index(drop=True), *args, inference="none")
        draws.append([getattr(fit, k) for k in BOOT[name]])
    close(list(got.se.values()), np.std(draws, axis=0, ddof=1), 1e-9)
    close(list(got.ci.values()), np.quantile(draws, [0.1, 0.9], axis=0).T, 1e-9)
    with pytest.warns(RuntimeWarning, match="need more than 10"):
        few = run(d, *args, inference="bootstrap", n_boot=10)
    assert few.se is None and few.ci is None


def test_yu_elwert_cluster_bootstrap(wage):
    """Whole clusters are drawn, a row without a cluster is left out, and the
    cluster may be one of the covariates (this ended in ``Singular matrix``)."""
    rng = np.random.default_rng(2)
    d = wage.sample(400, random_state=1).reset_index(drop=True)
    d["c"] = rng.integers(1, 31, 400).astype(float)
    d.loc[d.index[[3, 50]], "c"] = np.nan
    args = ("log_wage", "union", "female", ["educ", "c"])
    kw = dict(n_boot=12, seed=4)
    got = sp.yu_elwert_decompose(d, *args, cluster="c", **kw)
    keys = list(got.se)
    q = d.dropna(subset=["c"]).reset_index(drop=True)
    ids, rng, draws = np.unique(q["c"]), np.random.default_rng(4), []
    for _ in range(12):
        take = [np.flatnonzero(q["c"] == g) for g in rng.choice(ids, size=len(ids))]
        fit = sp.yu_elwert_decompose(
            q.iloc[np.concatenate(take)], *args, inference="none"
        )
        draws.append([getattr(fit, k) for k in keys])
    close([got.se[k] for k in keys], np.std(draws, axis=0, ddof=1), 1e-8)
    other = sp.yu_elwert_decompose(d.assign(k=d["c"]), *args, cluster="k", **kw)
    assert other.se == got.se
    with pytest.raises(sp.exceptions.DataInsufficient, match="only one group"):
        sp.yu_elwert_decompose(d[d["female"] == 1], *args, cluster="c", **kw)
    # two "clusters", one of which is each group: standard errors of zero
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="sampled"):
        sp.yu_elwert_decompose(d, *args, cluster="female", **kw)


# -- count models, dose response, trees -----------------------------------------------
@pytest.mark.parametrize("model", ["poisson", "nbreg", "zip", "zinb"])
def test_countfit_columns_and_number_of_counts(model):
    d = read("ldv_margins_counts.csv")
    fit = sp.countfit(data=d, y="y", x=["x", "f"], inflate=["z", "x"], max_count=14)
    block = fit.probabilities.query("model == @model")
    assert block["count"].tolist() == list(range(15))
    close(block["observed"], R["countfit"]["observed"], 1e-13)
    # two searches of a smooth likelihood, each to about 1e-9 of its optimum
    close(block["predicted"], R["countfit"][model], 2e-7)


@pytest.mark.parametrize("count_model", ["poisson", "negbin"])
def test_margins_of_the_probability_of_a_positive_count(count_model):
    """The likelihood of a hurdle model splits: this part is a logit, and
    ``marginaleffects`` takes the slopes of the ``glm`` fit."""
    d, want = read("ldv_margins_counts.csv"), R["positive"]
    fit = sp.hurdle("y ~ x + f | z + x + f", data=d, count_model=count_model)
    level = sp.margins_at(fit, data=d, at={}, predict="positive").iloc[0]
    close(level[["margin", "se"]], want["level"], 1e-7)
    t = sp.margins(fit, data=d, variables=want["terms"], predict="positive")
    t = t.set_index("variable").loc[want["terms"]]
    close(t["dy/dx"], want["dydx"], 1e-7)
    close(t["se"], want["se"], 1e-7)


@pytest.mark.parametrize("transform", ["log", "lnskew0", "bcskew0", "boxcox"])
def test_dose_response_after_a_transformation(transform):
    """``log`` is also Stata's ``doseresponse``
    (``test_gps_hirano_imbens_parity.py``), which vouches for the composition."""
    levels, want = [0.5, 1, 2, 3, 5, 8], R["dose"][transform]
    r = sp.dose_response(
        read("gps_hirano_imbens_data.csv"),
        "y",
        "t",
        ["x1", "x2", "x3"],
        method="hirano_imbens",
        transform=transform,
        doses=levels,
        n_bootstrap=0,
    )
    close(r.detail["response"], want["curve"], 1e-8)


def test_numeric_binary_outcome_grows_a_regression_tree():
    d = read("ctree_small.csv")
    names = [c for c in d if c != "y"]
    for task in ("regression", "auto"):
        fit = sp.ctree(d, "y", names, task=task, alpha=0.5)
        assert fit.task == "regression"
        assert fit.node_id.tolist() == R["tree"]["node"]
        close(fit.fitted, R["tree"]["fitted"], 1e-13)


# -- weighted moments ---------------------------------------------------------------
@pytest.fixture(scope="module")
def np_data():
    d = read("opt27_np.csv").dropna(subset=["y", "a", "w", "z", "wt", "m"])
    return d.set_index(np.arange(len(d))[::-1] * 2)


def test_standardized_2sls_with_weights(np_data):
    """The moments were taken of the data times ``sqrt(weights)``: 0.510 for
    the 0.494 of the regression on weighted z-scores."""
    fit = sp.ivreg("y ~ z + (a ~ m)", np_data, weights="wt")
    r = sp.standardize_coefs(fit, np_data, weights="wt")
    close(r.params[["a", "z"]], R["standard"]["b"], 1e-9)
    close(r.std_errors[["a", "z"]], R["standard"]["se"], 1e-9)
    assert abs(r.params["Intercept"]) < 1e-12
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="not the weights"):
        sp.standardize_coefs(fit, np_data, weights=np_data["wt"].to_numpy()[::-1])


@pytest.mark.parametrize("kind", ["perc", "norm", "basic", "bca"])
def test_bootstrap_intervals_on_the_resamples_of_r(np_data, monkeypatch, kind):
    """``inferences(method="boot", conf_type=)`` of marginaleffects, refitted
    here on the rows that its seed draws. marginaleffects averages every refit
    over the original rows, which is ``newdata=``; without it the average is
    over the drawn rows, so that the interval also covers the regressors."""
    from statspai.postestimation import inferences as module

    want = R["boot"]
    rows = iter(np.array(want["rows"]) - 1)

    class Drawn:
        def integers(self, low, high, size):
            assert low == 0 and high == size == len(np_data)
            return next(rows)

    d = np_data.assign(up=(np_data["y"] > 1).astype(int), sq=np_data["z"] ** 2)
    fit = sp.logit("up ~ a + z + sq", d)
    x = sp.avg_comparisons(fit, {"a": "sd", "z": "iqr"}, newdata=d)
    monkeypatch.setattr(module.np.random, "default_rng", lambda seed: Drawn())
    r = sp.inferences(x, "bootstrap", R=119, conf_type=kind)
    assert next(rows, None) is None and r["term"].tolist() == want["terms"]
    close(r["estimate"], want["estimate"], 1e-8)
    close(r[["conf_low", "conf_high"]].T, want[kind], 1e-7)


def test_weighted_density(np_data):
    ref = R["density"]
    r = sp.kdensity(
        np_data, "w", bandwidth=ref["h"], grid=np.array(ref["at"]), weights="wt"
    )
    close(r.density, ref["f"], 1e-9)


def test_bandwidth_rule_of_r(np_data):
    d = read("opt27_np.csv").dropna(subset=["y", "a", "w", "z", "u"])
    h = [sp.kdensity(d, "w", bw_method=k).bandwidth for k in ("nrd0", "silverman")]
    close(h, [R["density"]["nrd0"]] * 2, 1e-13)


def test_series_with_hc0():
    d, at = read("opt27_np.csv").dropna(subset=["u"]), R["density"]["at"]
    fit = sp.series("y ~ z", d.dropna(subset=["a"]), "w", order=3, grid=at, vce="hc0")
    curve, want = fit.model_info["function"], R["series"]
    close([fit.params["z"], fit.std_errors["z"]], [want["b"], want["se"]], 1e-9)
    close(curve["fit"], want["fit"], 1e-9)
    close(curve["se"], want["fit_se"], 1e-9)


def test_single_index_with_the_triangular_kernel():
    """np has no such kernel, so R minimises the criterion with its simplex.

    With twelve starts the search stopped at 0.250715, above the 0.250580 of
    R (and of four starts): it followed the lowest stop only. Around the
    minimum the criterion is flat and has kinks a distance of 1e-5 apart whose
    values differ by 1e-10 of it, so the minimum is compared to 1e-9 and the
    parameters, which move by the square root of that, to 1e-4 (observed
    9e-7)."""
    want = R["index"]
    r = sp.single_index(read("opt27_np.csv"), "s", ["a", "w", "z"], kernel="triangular")
    assert r.diagnostics["Criterion"] == pytest.approx(want["value"], rel=1e-9)
    close([*r.params, r.bandwidth], [*want["beta"], want["bw"]], 1e-4)
    # the criterion itself, at the point where R stopped
    from statspai.nonparametric.single_index import _Index

    q = read("opt27_np.csv").dropna(subset=["s", "a", "w", "z"])
    e = _Index(q["s"].to_numpy(), q[["a", "w", "z"]].to_numpy(), "triangular", False)
    at = e.criterion(np.array(want["beta"]), np.log(want["bw"]))[0]
    assert at == pytest.approx(want["value"], rel=1e-12)


# -- grids and margins ----------------------------------------------------------------
def test_grid_at_the_mode():
    """The most frequent value; of two equally frequent ones, the first seen."""
    d = pd.DataFrame(
        {"a": [3, 1, 1, 3, 2.5, np.nan, np.nan, np.nan], "b": list("yxxzxzzy")}
    )
    got = sp.datagrid(newdata=d, FUN="mode")
    assert got.to_dict("records") == [{"a": 3.0, "b": "x"}]


def test_step_and_column_names_of_margins(np_data):
    d = np_data.assign(up=(np_data["y"] > 1).astype(int))
    fit = sp.logit("up ~ a + w + I(w**2) + np.exp(z)", d)
    base = sp.margins(fit, d)
    exact = (fit.params["w"] + 2 * fit.params["I(w ** 2)"] * d["w"]).to_numpy()
    p = sp.predictions(fit)["estimate"].to_numpy()
    want = np.mean(p * (1 - p) * exact)
    for eps in (1e-6, 1e-5, 1e-4):  # a central difference: error eps^2
        t = sp.margins(fit, d, eps=eps).set_index("variable")
        assert t.loc["w", "dy/dx"] == pytest.approx(want, rel=1e-8)
        close(t["dy/dx"], base["dy/dx"], 1e-7)
        close(t["se"], base["se"], 1e-7)
        s = sp.avg_slopes(fit, "w", eps=eps).iloc[0]
        assert s["estimate"] == pytest.approx(want, rel=1e-8)
        unit = sp.slopes(fit, "w", eps=eps)
        close(unit["estimate"], p * (1 - p) * exact, 1e-7, 1e-10)
    names = {"variable": "term", "dy/dx": "estimate", "se": "std_error"}
    names.update(z="statistic", pvalue="p_value", ci_lower="conf_low")
    names["ci_upper"] = "conf_high"
    tidy = sp.margins(fit, d, tidy=True)
    pd.testing.assert_frame_equal(tidy, base.rename(columns=names))
    at = {"w": [0, 1]}
    a, b = (sp.margins_at(fit, d, at, tidy=k) for k in (False, True))
    names["margin"] = "estimate"
    pd.testing.assert_frame_equal(b, a.rename(columns=names))


@pytest.mark.parametrize(
    "change", ["iqr", "minmax", "sd", "pairwise", "reference", "sequential"]
)
@pytest.mark.parametrize("fun", [sp.slopes, sp.avg_slopes])
def test_a_slope_has_no_size_of_change(np_data, fun, change):
    """marginaleffects::slopes refuses a list of changes as well."""
    fit = sp.regress("y ~ a + w", np_data)
    with pytest.raises(sp.exceptions.MethodIncompatibility) as err:
        fun(fit, {"w": change})
    assert "comparisons" in err.value.recovery_hint


def test_named_settings_are_the_compared_defaults(np_data):
    """``alternative="each"``, ``category=`` and the conformal scores: the
    calls without them are compared with Stata and R
    (``test_choice_margins_at_parity.py``, ``test_ldv_margins_stata.py``,
    ``test_inferences_parity.py``)."""
    same = pd.testing.assert_frame_equal
    rng, n = np.random.default_rng(8), 150
    d = pd.DataFrame({"id": np.repeat(np.arange(n), 3), "alt": ["a", "b", "c"] * n})
    d["cost"], best = rng.uniform(1, 4, 3 * n), rng.gumbel(size=3 * n)
    u = (best - d["cost"]).to_numpy().reshape(n, 3)
    d["ch"] = (u == u.max(axis=1, keepdims=True)).ravel().astype(int)
    fit, at = sp.clogit("ch ~ cost", data=d, group="id", alt="alt"), {"cost": 2}
    for call in (
        lambda **k: sp.margins_at(fit, d, at, **k),
        lambda **k: sp.margins(fit, d, variables=["cost"], at=at, **k),
    ):
        same(call(alternative="each"), call())

    # the slopes when every alternative costs 2 are those of such data
    every = sp.margins(fit, d, variables=["cost"], at=at, alternative="simultaneous")
    given = sp.margins(fit, d.assign(cost=2.0), variables=["cost"])
    close(every[["dy/dx", "se"]], given[["dy/dx", "se"]], 1e-12)

    e = np_data.assign(kind=np.digitize(np_data["y"], [0.4, 1.6]))
    three = sp.mlogit("kind ~ a + w", data=e)
    every = sp.margins_at(three, e, {"a": [0, 1]})
    for k in (1, 2):
        one = sp.margins_at(three, e, {"a": [0, 1]}, category=k)
        same(one, every[every["outcome"] == k].reset_index(drop=True))

    train, calib, new = e.iloc[:45], e.iloc[45:75], e.iloc[75:]
    for score, model in (
        ("residual_abs", sp.regress("y ~ a + w", train)),
        ("softmax", sp.mlogit("kind ~ a + w", data=train)),
    ):
        table = sp.predictions(model, newdata=new, conf_level=0.8)
        plain, named = (
            sp.inferences(table, "conformal_split", data_calib=calib, **k)
            for k in ({}, {"conformal_score": score})
        )
        same(plain, named)
