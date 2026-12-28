"""Options of the panel tools: composed R numbers, refusals, search settings.

* ``panel_lm_test(test="slm")`` against ``splm::bsktest`` for a unit effect;
  its other alternatives and ``keane_runkle(vce=)`` against numbers composed in R from ``lm``, ``AER::ivreg`` and ``sandwich::vcovCL``
  (``_fixtures/_generate_opt27_panel_tools.R``); ``akm(cluster=)`` against
  ``fixest::feols``.
* ``interactive_fe``, ``xtfrontier``, ``zisf``, ``lcsf`` and ``frontier`` with
  a collinear regressor, and repeated rows of a unit and period.
* Iteration limits, tolerances and starting values: they decide when the
  search stops, so a tight and a loose setting must meet at one optimum.
"""

import json
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FX = pathlib.Path(__file__).parent / "_fixtures"
R = json.loads((FX / "opt27_panel_tools_R.json").read_text(encoding="utf-8"))
IFE = dict(y="y", id="unit", time="period", n_factors=2)
PANEL = dict(id="id", time="t")


@pytest.fixture(scope="module")
def ec():
    return pd.read_csv(FX / "panel_ec_data.csv")


@pytest.fixture(scope="module")
def ife():
    return pd.read_csv(FX / "panel_ife_data.csv")


@pytest.fixture(scope="module")
def sfa():
    """Frontier data: one draw with a unit-level and a row-level half normal."""
    rng = np.random.default_rng(31)
    n, periods = 60, 6
    d = pd.DataFrame(
        {
            "id": np.repeat(np.arange(n) * 3 + 1, periods),
            "t": np.tile(np.arange(periods), n),
            "x": rng.normal(size=n * periods),
            "z": rng.normal(size=n * periods),
        }
    )
    front = 2 + 0.5 * d.x - 0.3 * d.z + 0.3 * rng.normal(size=len(d))
    d["y"] = front - 0.9 * abs(rng.normal(size=len(d)))
    d["yu"] = front - 0.8 * np.repeat(abs(rng.normal(size=n)), periods)
    lucky = rng.random(len(d)) < 0.5
    d["yz"] = front - np.where(lucky, 0.0, 1.5 * abs(rng.normal(size=len(d))))
    d["count"] = rng.poisson(
        np.exp(0.3 * d.x) * np.repeat(rng.gamma(2, 0.5, n), periods)
    )
    # two technologies, far enough apart to be told from each other
    first = np.repeat(rng.random(n) < 0.45, periods)
    d["y2"] = np.where(first, 4 + 1.2 * d.x + 0.4 * d.z, 1 + 0.2 * d.x - 0.5 * d.z)
    d["y2"] += 0.25 * rng.normal(size=len(d)) - 0.6 * abs(rng.normal(size=len(d)))
    d["x2"] = 2 * d.x - 3
    return d


# ------------------------------------------------------------ composed in R


@pytest.mark.parametrize("sample", ["balanced", "holes"])
def test_standardised_lm_tests(ec, sample):
    d = ec[ec["holes"] != 1] if sample == "holes" else ec
    fit = sp.panel_lm_test(d, "y ~ x1 + x2", test="slm", **PANEL)
    t = fit.table.set_index(["test", "effect"])[["statistic", "pvalue"]]
    ref = R["slm"][sample]
    for key, row in {
        "individual": ("slm", "individual"),
        "time": ("slm", "time"),
        "honda": ("slm_honda", "twoways"),
        "kw": ("slm_kw", "twoways"),
    }.items():
        # p-values reach 1e-120, where one ulp of z is 1e-12 of p
        np.testing.assert_allclose(t.loc[row], ref[key], rtol=1e-9)


@pytest.mark.parametrize("key, formula", [("x1", "y1 ~ x1"), ("x1_x2", "y ~ x1 + x2")])
def test_standardised_lm_test_of_splm(ec, key, formula):
    """SLM1 of ``splm::bsktest``: the same z; splm doubles the tail."""
    fit = sp.panel_lm_test(ec, formula, test="slm", effect="individual", **PANEL)
    z, two_sided = R["slm1_splm"][key]
    row = fit.table.iloc[0]
    assert row["statistic"] == pytest.approx(z, rel=1e-11)
    assert 2 * row["pvalue"] == pytest.approx(two_sided, rel=1e-9)


@pytest.mark.parametrize("vce", ["nonrobust", "robust"])
def test_keane_runkle_variances(ec, vce):
    fit = sp.keane_runkle(
        ec,
        y="y1",
        x=["x1", "x2"],
        endog="y2",
        instruments=["x3", "x4", "w"],
        vce=vce,
        **PANEL,
    )
    ref = R["keane_runkle"]
    np.testing.assert_allclose(fit.params, ref["b"], rtol=1e-10)
    se = ref["se_robust" if vce == "robust" else "se_model"]
    np.testing.assert_allclose(fit.std_errors, se, rtol=1e-10)


@pytest.mark.parametrize("cluster", ["worker", "firm", "region"])
def test_worker_firm_covariates_with_clustered_errors(cluster):
    """fixest: worker effects nested in the worker clusters are not counted."""
    d = pd.read_csv(FX / "parts_m1_akm.csv").assign(region=lambda k: k["worker"] % 11)
    fit = sp.akm(
        d,
        "y",
        "worker",
        "firm",
        time="year",
        covariates=["x"],
        variance="none",
        connected="all",
        cluster=cluster,
    )
    ref = R["akm"][cluster]
    np.testing.assert_allclose(fit.params, ref["b"], rtol=1e-8)
    np.testing.assert_allclose(fit.std_errors, ref["se"], rtol=1e-8)


# ------------------------------------------------- what used to go unnoticed


def test_words_that_are_not_standard_errors_are_refused(ec):
    d = ec.assign(b=(ec["y"] > 0).astype(int))
    for word in ("classical", "iid"):
        with pytest.raises(sp.MethodIncompatibility, match="not a standard-error type"):
            sp.panel(d, "y ~ x1", entity="id", time="t", method="fe", robust=word)
    for fn in (sp.panel_logit, sp.panel_probit):
        for word in ("re", "cre"):
            with pytest.raises(sp.MethodIncompatibility, match="Unknown robust option"):
                fn(d, "b", ["x1"], method="re", robust=word, **PANEL)


def test_a_breakpoint_sample_is_a_mask_not_a_switch():
    d = pd.read_csv(FX / "portfolio_sort_data.csv")
    for word in (True, False):
        with pytest.raises(sp.MethodIncompatibility, match="breakpoint_sample has 1"):
            sp.assign_portfolios(d, "signal", time="month", breakpoint_sample=word)
        with pytest.raises(sp.MethodIncompatibility, match="breakpoint_sample has 1"):
            sp.portfolio_sort(d, "ret", "signal", time="month", breakpoint_sample=word)


def test_interactive_effects_on_rows_that_repeat(ife):
    """The second row of a unit and period used to replace the first."""
    twice = pd.concat([ife, ife.iloc[[3]].assign(y=9.0)])
    with pytest.raises(sp.MethodIncompatibility, match="1 rows repeat"):
        sp.interactive_fe(twice, x=["xa", "xb"], **IFE)
    with pytest.raises(sp.DataInsufficient, match="no residual degrees"):
        sp.interactive_fe(ife, x=["xa", "xb"], **{**IFE, "n_factors": 15})


@pytest.mark.parametrize("vce", ["robust", "nonrobust"])
def test_interactive_effects_omit_a_collinear_regressor(ife, vce):
    alone = sp.interactive_fe(ife, x=["xa", "xb"], vce=vce, **IFE)
    d = ife.assign(xc=2 * ife["xa"])
    with pytest.warns(UserWarning, match="xc omitted because of collinearity"):
        fit = sp.interactive_fe(d, x=["xa", "xb", "xc"], vce=vce, **IFE)
    assert list(fit.params.index) == ["xa", "xb"]
    np.testing.assert_allclose(fit.params, alone.params, rtol=1e-12)
    np.testing.assert_allclose(fit.std_errors, alone.std_errors, rtol=1e-12)


def test_keane_runkle_refuses_a_collinear_regressor(ec):
    d = ec.assign(x5=2 * ec["x1"] - 3)
    with pytest.raises(sp.IdentificationFailure, match="rank deficient"):
        sp.keane_runkle(d, y="y1", x=["x1", "x2", "x5"], **PANEL)


FRONTIERS = {
    "zisf": lambda d, x, **k: sp.zisf(d, "yz", x, **k),
    "lcsf": lambda d, x, **k: sp.lcsf(d, "y2", x, **k),
    "ti": lambda d, x, **k: sp.xtfrontier(d, "yu", x, model="ti", **PANEL, **k),
    "tre": lambda d, x, **k: sp.xtfrontier(d, "y", x, model="tre", **PANEL, **k),
    "half-normal": lambda d, x, **k: sp.frontier(d, "y", x, **k),
}


@pytest.mark.parametrize("model", list(FRONTIERS))
def test_frontiers_omit_a_collinear_regressor(sfa, model):
    """x2 = 2 x - 3 left the likelihood flat: missing or huge standard errors."""
    alone = FRONTIERS[model](sfa, ["x", "z"])
    with pytest.warns(UserWarning, match="x2 omitted because of collinearity"):
        fit = FRONTIERS[model](sfa, ["x", "z", "x2"])
    np.testing.assert_allclose(fit.params, alone.params, rtol=1e-12)
    np.testing.assert_allclose(fit.std_errors, alone.std_errors, rtol=1e-12)


def test_a_frontier_scale_equation_omits_a_collinear_term(sfa):
    alone = sp.frontier(sfa, "y", ["x"], usigma=["z"])
    d = sfa.assign(z2=1 - sfa["z"])
    with pytest.warns(UserWarning, match="z2 omitted because of collinearity"):
        fit = sp.frontier(d, "y", ["x"], usigma=["z", "z2"])
    np.testing.assert_allclose(fit.params, alone.params, rtol=1e-12)


# -------------------------------------------------------- where a search stops

SEARCHES = {
    "interactive_fe": (
        lambda d, **k: sp.interactive_fe(d["ife"], x=["xa", "xb"], **IFE, **k),
        [dict(maxiter=500), dict(tol=1e-8), dict(tol=1e-12)],
    ),
    "frontier": (
        lambda d, **k: FRONTIERS["half-normal"](d["sfa"], ["x", "z"], **k),
        [dict(maxiter=5000), dict(tol=1e-7), dict(tol=1e-12)],
    ),
    "xtfrontier": (
        lambda d, **k: FRONTIERS["ti"](d["sfa"], ["x", "z"], **k),
        [dict(maxiter=5000), dict(tol=1e-7), dict(tol=1e-12)],
    ),
    "zisf": (
        lambda d, **k: FRONTIERS["zisf"](d["sfa"], ["x", "z"], **k),
        [dict(maxiter=5000), dict(tol=1e-8), dict(tol=1e-12)],
    ),
    "lcsf": (
        lambda d, **k: FRONTIERS["lcsf"](d["sfa"], ["x", "z"], **k),
        [dict(maxiter=5000), dict(tol=1e-8), dict(tol=1e-12)],
    ),
    "xtpoisson": (
        lambda d, **k: sp.xtpoisson(d["sfa"], "count", ["x", "z"], id="id", **k),
        [dict(maxiter=2000), dict(tol=1e-8), dict(tol=1e-13)],
    ),
    "mixed": (
        lambda d, **k: sp.mixed(d["sfa"], "yu", ["x", "z"], "id", **k),
        [dict(maxiter=2000), dict(tol=1e-7), dict(tol=1e-12)],
    ),
}


@pytest.mark.parametrize("name", list(SEARCHES))
def test_search_settings_reach_the_same_optimum(ife, sfa, name):
    fit, settings = SEARCHES[name]
    d = {"ife": ife, "sfa": sfa}
    base = fit(d)
    assert np.all(np.isfinite(base.std_errors))
    for how in settings:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            again = fit(d, **how)
        # moved by less than a millionth of a standard error
        gap = abs(again.params - base.params) / base.std_errors
        assert gap.max() < 1e-6, (how, gap.max())
        np.testing.assert_allclose(again.std_errors, base.std_errors, rtol=1e-6)


def test_starting_values_do_not_move_the_frontier(sfa):
    base = sp.frontier(sfa, "y", ["x", "z"])
    start = base.params.to_numpy() + np.array([0.3, -0.2, 0.2, 0.5, -0.4])
    again = sp.frontier(sfa, "y", ["x", "z"], start=start)
    assert (abs(again.params - base.params) / base.std_errors).max() < 1e-6
    np.testing.assert_allclose(again.std_errors, base.std_errors, rtol=1e-6)


def test_iterated_system_settings(ec):
    eqs = {"a": ("y1", ["x1", "x2"]), "b": ("y", ["x1", "x3"])}
    base = sp.panel_system(eqs, ec, id="id", iterate=True)
    for how in (dict(maxiter=2000), dict(tol=1e-13)):
        again = sp.panel_system(eqs, ec, id="id", iterate=True, **how)
        gap = abs(again.params - base.params) / base.std_errors
        assert gap.max() < 1e-6, (how, gap.max())
    once = sp.panel_system(eqs, ec, id="id")
    assert (abs(once.params - base.params) / base.std_errors).max() > 1e-4


def test_lognormal_rates_settings():
    rng = np.random.default_rng(5)
    pop = np.round(rng.uniform(200, 5000, 60))
    cases = rng.poisson(pop * 0.01 * np.exp(0.5 * rng.normal(size=60)))
    base = sp.eb_rates(cases, pop, method="lognormal").table["eb"]
    for how in (dict(maxiter=50000), dict(tol=1e-10), dict(tol=1e-14)):
        again = sp.eb_rates(cases, pop, method="lognormal", **how).table["eb"]
        np.testing.assert_allclose(again, base, rtol=1e-8)


def test_metafrontier_feasibility_tolerance(sfa):
    d = sfa.assign(g=np.where(sfa["id"] % 2 == 0, "a", "b"))
    base = sp.metafrontier(d, "y", ["x", "z"], group="g")
    for lp_tol in (1e-9, 1e-6):
        again = sp.metafrontier(d, "y", ["x", "z"], group="g", lp_tol=lp_tol)
        np.testing.assert_allclose(again.beta_meta, base.beta_meta, rtol=1e-6)
