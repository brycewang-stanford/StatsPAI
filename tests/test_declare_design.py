"""Known answers for ``sp.declare_design``, ``redesign``, ``diagnose_design``."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility


def _one_sample(rng, n, mu):
    return pd.DataFrame({"Y": mu + rng.normal(size=n)})


def _t_test(data):
    y = data["Y"].to_numpy()
    n, se = len(y), y.std(ddof=1) / np.sqrt(len(y))
    half = stats.t.ppf(0.975, n - 1) * se
    return {
        "estimate": y.mean(),
        "std_error": se,
        "ci_lower": y.mean() - half,
        "ci_upper": y.mean() + half,
        "pvalue": 2 * stats.t.sf(abs(y.mean() / se), n - 1),
    }


def test_exact_power_coverage_and_spread():
    n, mu = 20, 0.4
    design = sp.declare_design(_one_sample, "@mu", _t_test, n=n, mu=mu)
    row = sp.diagnose_design(design, sims=2000, seed=11).table.iloc[0]
    crit = stats.t.ppf(0.975, n - 1)
    shift = mu * np.sqrt(n)
    power = stats.nct.sf(crit, n - 1, shift) + stats.nct.cdf(-crit, n - 1, shift)
    truth = {
        "bias": 0.0,
        "mean_estimand": mu,
        "sd_estimate": 1 / np.sqrt(n),
        "rmse": 1 / np.sqrt(n),
        "power": power,
        "coverage": 0.95,
        "type_s_rate": stats.nct.cdf(-crit, n - 1, shift) / power,
    }
    for name, value in truth.items():
        # three Monte Carlo errors; a share of exactly 0 has none
        slack = 3 * row[f"mcse_{name}"] + 1e-3
        assert abs(row[name] - value) < slack, name


def test_monte_carlo_errors_are_calibrated():
    # 300 diagnoses of 400 simulations each: the spread of a diagnosand over
    # them is what its reported error estimates
    rng = np.random.default_rng(5)
    reps, sims = 300, 400
    est = 0.3 + 0.2 * rng.standard_t(8, size=(reps, sims))
    frame = pd.DataFrame(
        {
            "design": np.repeat([f"d{r}" for r in range(reps)], sims),
            "estimate": est.ravel(),
            "estimand": 0.25,
            "std_error": 0.2,
        }
    )
    z = frame["estimate"] / 0.2
    frame["pvalue"] = 2 * stats.norm.sf(np.abs(z))
    frame["ci_lower"] = frame["estimate"] - 1.96 * 0.2
    frame["ci_upper"] = frame["estimate"] + 1.96 * 0.2
    table = sp.diagnose_design(frame).table
    for name in ["bias", "sd_estimate", "rmse", "power", "coverage"]:
        ratio = table[name].std(ddof=1) / table[f"mcse_{name}"].mean()
        # the sd of 300 values is known to about 4 per cent
        assert ratio == pytest.approx(1.0, abs=0.15), name


def _potential(rng, n, tau, spread=0.0):
    u, v = rng.normal(size=(2, n))
    return pd.DataFrame({"Y0": u, "Y1": u + tau + spread * v})


def test_inquiry_stages_differ():
    kw = dict(
        sampling={"n": 20},
        assignment={"prob": [0.5, 0.5]},
        measurement={"Y": ("Y0", "Y1")},
        n=200,
        tau=1.0,
        spread=2.0,
    )
    inquiry = {"ATE": "Y1 - Y0"}
    pop = sp.declare_design(_potential, inquiry, "Y ~ Z", **kw)
    sat = sp.declare_design(_potential, inquiry, "Y ~ Z", inquiry_stage="sample", **kw)
    data = pop.draw(seed=4)
    assert len(data) == 20 and data["Z"].sum() == 10
    np.testing.assert_array_equal(
        data["Y"], np.where(data["Z"] == 1, data["Y1"], data["Y0"])
    )
    # the sample effect is the mean over the rows drawn, the other over all 200
    assert sat.run(seed=4)["estimand"][0] == pytest.approx(
        (data["Y1"] - data["Y0"]).mean(), rel=1e-12
    )
    assert pop.run(seed=4)["estimand"][0] != sat.run(seed=4)["estimand"][0]
    assert pop.run(seed=4)["estimate"][0] == sat.run(seed=4)["estimate"][0]


def test_steps_as_functions_equal_the_dict_form():
    by_dict = sp.declare_design(
        _potential,
        "Y1 - Y0",
        "Y ~ Z",
        measurement={"Y": ("Y0", "Y1")},
        assignment=lambda data: np.arange(len(data)) % 2,
        n=30,
        tau=0.5,
    )

    def reveal(data):
        return data.assign(Y=data["Y0"] + data["Z"] * (data["Y1"] - data["Y0"]))

    by_function = sp.declare_design(
        _potential,
        lambda data: (data["Y1"] - data["Y0"]).mean(),
        lambda d: sp.regress("Y ~ Z", data=d, vce="hc2"),
        measurement=reveal,
        assignment=lambda d: d.assign(Z=np.arange(len(d)) % 2),
        n=30,
        tau=0.5,
    )
    cols = ["estimate", "std_error", "pvalue", "estimand"]
    np.testing.assert_allclose(
        by_dict.run(seed=8)[cols], by_function.run(seed=8)[cols], rtol=1e-12
    )


def test_dollar_names_reach_the_dict_steps():
    design = sp.declare_design(
        _potential,
        "Y1 - Y0",
        "Y ~ Z",
        sampling={"n": "$m"},
        assignment={"prob": [0.5, 0.5], "treatment_col": "Z"},
        measurement={"Y": ("Y0", "Y1")},
        n=100,
        tau=0.0,
        m=10,
    )
    sizes = [len(d.draw(seed=1)) for d in sp.redesign(design, m=[10, 40])]
    assert sizes == [10, 40]
    broken = sp.declare_design(
        _potential, 0.0, "Y0 ~ 1", sampling={"n": "$k"}, n=9, tau=0
    )
    with pytest.raises(MethodIncompatibility, match="names no parameter"):
        broken.draw(seed=1)


def test_redesign_grid_and_zip():
    design = sp.declare_design(_one_sample, "@mu", _t_test, n=10, mu=0.0)
    grid = sp.redesign(design, n=[10, 20], mu=[0.0, 0.5, 1.0])
    assert [(d.parameters["n"], d.parameters["mu"]) for d in grid] == [
        (n, mu) for n in (10, 20) for mu in (0.0, 0.5, 1.0)
    ]
    pairs = sp.redesign(design, expand=False, n=[10, 20], mu=[0.0, 0.5])
    assert [d.label for d in pairs] == ["n=10, mu=0.0", "n=20, mu=0.5"]
    assert design.parameters == {"n": 10, "mu": 0.0}
    with pytest.raises(MethodIncompatibility, match="no parameter"):
        sp.redesign(design, N=[10])
    with pytest.raises(MethodIncompatibility, match="equally many"):
        sp.redesign(design, expand=False, n=[10, 20], mu=[0.0, 0.5, 1.0])
    with pytest.raises(DataInsufficient, match="empty"):
        sp.redesign(design, n=[])


def test_designs_share_random_numbers():
    design = sp.declare_design(_one_sample, "@mu", _t_test, n=10, mu=0.0)
    res = sp.diagnose_design(sp.redesign(design, mu=[0.0, 2.0]), sims=20, seed=3)
    wide = res.simulations.pivot(index="sim", columns="design", values="estimate")
    # the same errors in both designs, so the estimates differ by exactly 2
    np.testing.assert_allclose(wide["mu=2.0"] - wide["mu=0.0"], 2.0, rtol=1e-12)
    again = sp.diagnose_design(sp.redesign(design, mu=[0.0, 2.0]), sims=20, seed=3)
    pd.testing.assert_frame_equal(res.table, again.table)


def test_targets_terms_and_own_diagnosands():
    design = sp.declare_design(
        lambda rng, n: pd.DataFrame(rng.normal(size=(n, 2)), columns=["a", "b"]).assign(
            y=lambda d: d["a"] + 3 * d["b"]
        ),
        {"slope_a": 1.0, "slope_b": 3.0},
        {"on_a": "y ~ a + b", "on_b": "y ~ a + b"},
        targets={"on_a": "slope_a", "on_b": ["slope_b"]},
        term={"on_a": "a", "on_b": "b"},
        n=12,
    )
    res = sp.diagnose_design(
        design, sims=5, seed=0, diagnosands={"worst": lambda d: d["estimate"].max()}
    )
    assert list(res.table["inquiry"]) == ["slope_a", "slope_b"]
    # y has no noise, so both slopes are recovered exactly
    np.testing.assert_allclose(res.table["worst"], [1.0, 3.0], rtol=1e-12)
    np.testing.assert_allclose(res.table["bias"], 0.0, atol=1e-12)


def test_failures_and_warnings_are_counted():
    import warnings

    def picky(data):
        if data["Y"].mean() > 0:
            raise ValueError("no")
        warnings.warn("careful", UserWarning, stacklevel=2)
        return data["Y"].mean()

    design = sp.declare_design(_one_sample, 0.0, picky, n=5, mu=0.0)
    with pytest.raises(ValueError, match="no"):
        sp.diagnose_design(design, sims=30, seed=1)
    with pytest.warns(UserWarning) as seen:
        res = sp.diagnose_design(design, sims=30, seed=1, on_error="skip")
    assert 0 < res.n_failed < 30
    assert len(res.simulations) == 30 - res.n_failed
    assert res.warnings == {"careful": 30 - res.n_failed}
    assert any(f"{res.n_failed} simulations failed" in str(w.message) for w in seen)
    always = sp.declare_design(_one_sample, 0.0, picky, n=5, mu=50.0)
    with pytest.raises(DataInsufficient, match="every simulation"):
        sp.diagnose_design(always, sims=3, seed=1, on_error="skip")


def test_missing_parts_stay_missing():
    design = sp.declare_design(
        _one_sample, 0.0, lambda data: data["Y"].mean(), n=5, mu=0.0
    )
    row = sp.diagnose_design(design, sims=10, seed=1).table.iloc[0]
    assert np.isnan(row["power"]) and np.isnan(row["coverage"])
    assert np.isfinite(row["bias"])


def test_plot_and_tidy_hold_the_table():
    pytest.importorskip("matplotlib").use("Agg")
    design = sp.declare_design(_one_sample, "@mu", _t_test, n=10, mu=0.5)
    res = sp.diagnose_design(sp.redesign(design, n=[40, 10]), sims=30, seed=1)
    long = res.tidy()
    power = long[long["diagnosand"] == "power"].set_index("n")["value"]
    ax = res.plot("n")
    line = ax.containers[0].lines[0]
    np.testing.assert_allclose(line.get_xdata(orig=False), [10, 40])
    np.testing.assert_allclose(line.get_ydata(orig=False), [power[10], power[40]])
    with pytest.raises(MethodIncompatibility, match="cannot plot"):
        res.plot("mu")


@pytest.mark.parametrize(
    "change, match",
    [
        (dict(model=pd.DataFrame()), "model must be"),
        (dict(estimator={}), "at least one"),
        (dict(estimator=3.0), "formula or a function"),
        (dict(inquiry_stage="later"), "inquiry_stage"),
        (dict(targets={"estimator": "other"}), "unknown names"),
        (dict(rng=1), "cannot be called"),
    ],
)
def test_bad_declarations(change, match):
    args = dict(model=_one_sample, inquiry=0.0, estimator="Y ~ 1", n=5, mu=0.0)
    args.update(change)
    with pytest.raises(MethodIncompatibility, match=match):
        sp.declare_design(**args)


def test_a_step_asking_for_an_undeclared_value():
    design = sp.declare_design(_one_sample, 0.0, _t_test, n=5)
    with pytest.raises(MethodIncompatibility, match="asks for 'mu'"):
        design.draw(seed=1)
