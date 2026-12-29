"""What the oaxaca / xtunitroot / sqreg / mprobit / hausman translations read,
what they refuse, and the input forms added to the functions behind them."""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(4)
    n = 400
    x, w = rng.normal(size=n), rng.normal(size=n)
    v = np.column_stack([np.zeros(n), 0.2 + 0.7 * x, -0.3 - 0.4 * x + 0.5 * w])
    return pd.DataFrame(
        {
            "x": x,
            "w": w,
            "g": rng.integers(0, 2, n),
            "c": rng.integers(1, 21, n),
            "m": 1 + (v + rng.normal(size=(n, 3))).argmax(axis=1),
            "y": 1 + x + rng.normal(size=n),
        },
        index=np.arange(n)[::-1] + 7,
    )


@pytest.mark.parametrize(
    "line, tool, expected",
    [
        ("oaxaca y x w, by(g)", "oaxaca",
         {"reference": 0, "vce": "analytic", "means": "stochastic"}),
        ("oaxaca y x, by(g) w(0) vce(r)", "oaxaca", {"reference": 1, "vce": "robust"}),
        ("oaxaca y x, by(g) omega", "oaxaca", {"reference": "pooled", "vce": "suest"}),
        ("oaxaca y x, by(g) fix nod", "oaxaca", {"means": "fixed", "detail": False}),
        ("sqreg y x", "sqreg", {"quantiles": [0.5], "reps": 20}),
        ("sqreg y x, q(10 .5) r(50)", "sqreg", {"quantiles": [0.1, 0.5], "reps": 50}),
        ("mprobit m x, b(2) nocons vce(cl c)", "mprobit",
         {"base": 2, "constants": False, "vce": "cluster", "cluster": "c"}),
        ("xtunitroot llc y, i(c) t(t)", "panel_unitroot", {"lags": 1, "trend": "c"}),
        ("xtunitroot hadri y, trend i(c) t(t)", "panel_unitroot",
         {"robust": False, "trend": "ct", "time": "t"}),
    ],
)  # fmt: skip
def test_translation(line, tool, expected):
    out = sp.from_stata(line)
    assert out["ok"] and out["tool"] == tool and not out["untranslated_options"]
    assert {k: out["arguments"][k] for k in expected} == expected


@pytest.mark.parametrize(
    "line, words",
    [
        ("oaxaca y x", "by()"),
        ("oaxaca y x, by(g) pooled", "omega"),
        ("oaxaca y x, by(g) swap", "swap"),
        ("oaxaca y x, by(g) weight(.3)", "weight(.3)"),
        ("oaxaca y x, by(g) weight(1) omega", "exclude"),
        ("oaxaca y x, by(g) threefold(reverse)", "reverse"),
        ("oaxaca y x, by(g) cluster(c)", "cluster c"),
        ("oaxaca y x, by(g) omega nosuest", "nosuest"),
        ("oaxaca y i.g, by(g)", "plain variable"),
        ("sqreg y x, q(120)", "quantiles"),
        ("sqreg y x, reps(1)", "reps"),
        ("mprobit m x, probitparam", "sqrt(2)"),
        ("mprobit m x, base(car)", "label"),
        ("mprobit m x, vce(bootstrap)", "bootstrap"),
        ("xtunitroot breitung y", "breitung"),
        ("xtunitroot llc y, t", "trend"),
        ("xtunitroot llc y, lags(aic 5)", "aic 5"),
        ("xtunitroot llc y, trend nocons", "exclude"),
        ("xtunitroot fisher y, pperron lags(1)", "pperron"),
        ("xtunitroot fisher y, dfuller", "lags"),
        ("xtunitroot fisher y, dfuller drift lags(1)", "drift"),
        ("xtunitroot y", "<test>"),
        ("hausman fe re", "estimates store"),
    ],
)
def test_refusal_names_the_reason(line, words):
    out = sp.from_stata(line)
    assert not out["ok"] and words in out["error"]


@pytest.mark.parametrize(
    "line",
    [
        "oaxaca y x, by(g) relax",
        "sqreg y x [pw=w]",
        "mprobit m x, constraints(1)",
        "xtset c y\nxtunitroot llc y, demean",
        "xtset c y\nxtunitroot hadri y, kernel(bartlett 3)",
    ],
)
def test_an_option_without_translation_does_not_run(line, frame):
    with pytest.raises(ValueError, match="not translated|cannot"):
        sp.stata(line, data=frame)


def test_test_after_a_result_without_coefficients(frame):
    with pytest.raises(ValueError, match="coefficient"):
        sp.stata("oaxaca y x, by(g)\ntest x", data=frame)


# ------------------------------------------------------------------ sp.mprobit
def _long(frame, zs):
    alts = sorted(frame["m"].unique())
    long = frame.loc[frame.index.repeat(len(alts)), ["m", "c", *zs]].copy()
    long["case"] = long.index
    long["alt"] = np.tile(alts, len(frame))
    long["ch"] = (long["m"] == long["alt"]).astype(int)
    return long


def test_wide_form_is_the_long_form(frame):
    zs = ["x", "w"]
    long = sp.mprobit(
        _long(frame, zs), y="ch", case_vars=zs, chid="case", alt="alt", base=2,
        correlation="independent", stddev="homoskedastic", cluster="c",
    )  # fmt: skip
    wide = sp.mprobit(frame, y="m", case_vars=zs, base=2, cluster="c")
    np.testing.assert_allclose(wide.params, long.params, rtol=1e-9)
    np.testing.assert_allclose(wide.std_errors, long.std_errors, rtol=2e-7)
    assert wide.data_info["nobs"] == len(frame)
    assert wide.data_info["dependent_var"] == "m"
    P = wide.model_info["probabilities"]
    assert list(P.index) == list(frame.index)
    np.testing.assert_allclose(
        P, long.model_info["probabilities"].reindex(frame.index), rtol=1e-8
    )


def test_wide_form_base_labels_and_missing_values(frame):
    data = frame.copy()
    data["m"] = data["m"].astype(float)
    data.iloc[:9, data.columns.get_loc("x")] = np.nan
    data.iloc[9:12, data.columns.get_loc("m")] = np.nan
    fit = sp.mprobit(data, y="m", case_vars="x")
    kept = data.dropna(subset=["x", "m"])
    top = int(kept["m"].value_counts().idxmax())
    assert fit.model_info["base"] == top  # as Stata, not the first one
    assert set(fit.params.index) == {
        f"{a}:{v}" for a in {1, 2, 3} - {top} for v in ("x", "_cons")
    }
    assert fit.data_info["nobs"] == len(kept)
    words = data.assign(m=data["m"].map({1: "bus", 2: "car", 3: "rail"}))
    named = sp.mprobit(words, y="m", case_vars="x")
    np.testing.assert_allclose(named.params, fit.params, rtol=1e-10)
    category = sp.mprobit(words.assign(m=words["m"].astype("category")), "m",
                          case_vars="x")  # fmt: skip
    np.testing.assert_allclose(category.params, fit.params, rtol=1e-10)


def test_wide_form_predict_and_margins(frame):
    fit = pickle.loads(pickle.dumps(sp.mprobit(frame, y="m", case_vars=["x", "w"])))
    inside = fit.predict()
    np.testing.assert_allclose(fit.predict(frame), inside, rtol=1e-12)
    new = pd.DataFrame({"x": [0.0, 1.0], "w": [0.0, -1.0]}, index=["a", "b"])
    out = fit.predict(new)
    assert list(out.index) == ["a", "b"]
    np.testing.assert_allclose(out.sum(axis=1), 1.0, atol=1e-8)
    with pytest.raises(ValueError, match="not in the new data"):
        fit.predict(new[["x"]])
    with pytest.raises(ValueError, match="missing values"):
        fit.predict(new.assign(x=[np.nan, 0.0]))
    # average derivative of the probabilities, by central differences
    h = 1e-4
    up, down = (fit.predict(frame.assign(x=frame["x"] + s * h)) for s in (1, -1))
    slope = ((up - down) / (2 * h)).mean().to_numpy()
    table = sp.margins(fit, data=frame, variables=["x"])
    np.testing.assert_allclose(table["dy/dx"], slope, atol=1e-7)
    part = frame["w"] > 0
    table = sp.margins(fit, data=frame, variables=["x"], subset="w > 0")
    slope = ((up - down) / (2 * h))[part].mean().to_numpy()
    np.testing.assert_allclose(table["dy/dx"], slope, atol=1e-7)


@pytest.mark.parametrize(
    "kwargs, words",
    [
        ({"x": "x"}, "case_vars="),
        ({"constants": False}, "no regressor"),
        ({"case_vars": "x", "chid": "c"}, "go together"),
        ({"case_vars": "x", "base": 9}, "not an alternative"),
    ],
)
def test_wide_form_input_errors(kwargs, words, frame):
    with pytest.raises(ValueError, match=words):
        sp.mprobit(frame, y="m", **kwargs)


def test_wide_form_rejects_a_continuous_outcome(frame):
    with pytest.raises(ValueError, match="distinct values"):
        sp.mprobit(frame, y="y", case_vars="x")


# ------------------------------------------------------------------- sp.oaxaca
def test_oaxaca_group_with_any_two_values(frame):
    base = sp.oaxaca(frame, y="y", group="g", x=["x", "w"])
    for recode in (lambda g: g + 1, lambda g: g == 1,
                   lambda g: g.map({0: "men", 1: "women"})):  # fmt: skip
        other = sp.oaxaca(frame.assign(g=recode(frame["g"])), "y", "g", ["x", "w"])
        assert other.overall == base.overall
    assert list(other.group_means.index) == ["g=men", "g=women", "difference"]
    assert list(base.group_means.index) == ["g=0", "g=1", "difference"]


def test_oaxaca_needs_two_groups(frame):
    with pytest.raises(ValueError, match="two distinct values"):
        sp.oaxaca(frame, y="y", group="c", x=["x"])
    with pytest.raises(ValueError, match="two distinct values"):
        sp.oaxaca(frame.assign(g=0), y="y", group="g", x=["x"])


def test_no_warning_from_a_clean_wide_fit(frame):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sp.mprobit(frame, y="m", case_vars=["x"])
