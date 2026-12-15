"""Known truths of ``sp.mvprobit``. Stata comparisons are in
``tests/reference_parity/test_probit_systems_parity.py``."""

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import ColumnNotFound, MethodIncompatibility
from statspai.regression._mvprobit_likelihood import joint_probability


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(4)
    n = 400
    R = np.array([[1, 0.5, 0.2], [0.5, 1, -0.3], [0.2, -0.3, 1]])
    e = rng.multivariate_normal(np.zeros(3), R, size=n)
    d = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n)})
    d["y1"] = (0.3 + 0.6 * d.x + e[:, 0] > 0).astype(int)
    d["y2"] = (0.5 * d.x - 0.4 * d.z + e[:, 1] > 0).astype(int)
    d["y3"] = (0.3 * d.z + e[:, 2] > 0).astype(int)
    d["g"] = np.arange(n) % 40
    d.index = [f"r{i}" for i in range(n)]
    return d


@pytest.fixture(scope="module")
def two(data):
    return sp.mvprobit(["y1 ~ x", "y2 ~ x + z"], data)


def test_two_equations_are_biprobit(data, two):
    ref = sp.biprobit(data, "y1", "y2", ["x"], ["x", "z"])
    names = ["y1:Intercept", "y1:x", "y2:Intercept", "y2:x", "y2:z"]
    b = ref.params[[n.replace("y", "eq") for n in names]].to_numpy()
    # a 20-point rule here, the bivariate normal integral there
    np.testing.assert_allclose(two.params[names], b, atol=2e-5)
    assert np.tanh(two.params["atanhrho_21"]) == pytest.approx(
        ref.params["rho"], abs=2e-5
    )


def test_independence_test_compares_with_separate_probits(data, two):
    ll = sum(sp.probit(f, data).model_info["ll"] for f in ("y1 ~ x", "y2 ~ x + z"))
    info = two.model_info
    assert info["lr_independence"] == pytest.approx(2 * (info["ll"] - ll), rel=1e-6)
    assert info["lr_independence_df"] == 1


def test_predictions_are_normal_probabilities(data, two):
    xb = two.predict(what="xb")
    marginal = two.predict(what="marginal")
    np.testing.assert_allclose(marginal, stats.norm.cdf(xb), atol=1e-14)
    assert marginal.index.equals(data.index)
    R = two.model_info["correlation"].to_numpy()
    direct = [stats.multivariate_normal.cdf(v, cov=R) for v in xb.to_numpy()[:20]]
    np.testing.assert_allclose(two.predict(what="all_one")[:20], direct, atol=1e-7)
    # Pr(1,1) + Pr(1,0) + Pr(0,1) + Pr(0,0) = 1
    both, none = two.predict(what="all_one"), two.predict(what="all_zero")
    union = marginal.sum(axis=1) - both
    np.testing.assert_allclose(union + none, 1.0, atol=1e-7)
    new = data.head(3).drop(columns=["y1", "y2"])
    pd.testing.assert_frame_equal(two.predict(new), marginal.head(3))


def test_probabilities_of_all_outcomes_add_to_one():
    rng = np.random.default_rng(0)
    R = np.full((4, 4), 0.3) + 0.7 * np.eye(4)
    xb = rng.normal(size=(5, 4))
    U = rng.random((5, 3, 20000))
    total = np.zeros(5)
    for signs in itertools.product([-1.0, 1.0], repeat=4):
        q = np.tile(signs, (5, 1))
        total += joint_probability(q * xb, q, R, U, np.full(20000, 1 / 20000))
    np.testing.assert_allclose(total, 1.0, atol=0.005)  # simulation error


def test_three_equations_recover_the_truth_and_report_rho(data):
    fit = sp.mvprobit(
        {"a": "y1 ~ x", "b": "y2 ~ x + z", "c": "y3 ~ z"}, data, n_draws=60
    )
    truth = {"a:x": 0.6, "b:x": 0.5, "b:z": -0.4, "c:z": 0.3}
    for name, value in truth.items():
        assert abs(fit.params[name] - value) < 3.5 * fit.std_errors[name]
    rho = fit.model_info["rho"]
    for name, value in {"rho_21": 0.5, "rho_31": 0.2, "rho_32": -0.3}.items():
        row = rho.loc[name]
        assert abs(row["rho"] - value) < 3.5 * row["std_error"]
        assert -1 < row["ci_lower"] < row["rho"] < row["ci_upper"] < 1
    delta = (1 - rho["rho"] ** 2).to_numpy() * fit.std_errors.iloc[-3:].to_numpy()
    np.testing.assert_allclose(rho["std_error"], delta, rtol=1e-10)


def test_singleton_clusters_are_the_robust_variance(data):
    eqs = ["y1 ~ x", "y3 ~ z"]
    d = data.assign(own=np.arange(len(data)))
    a = sp.mvprobit(eqs, d, vce="robust")
    b = sp.mvprobit(eqs, d, cluster="own")
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-10)


def test_rows_missing_in_one_equation_leave_the_system(data):
    d = data.copy()
    d.loc[d.index[:25], "z"] = np.nan
    fit = sp.mvprobit(["y1 ~ x", "y2 ~ x + z"], d)
    ref = sp.mvprobit(["y1 ~ x", "y2 ~ x + z"], data.iloc[25:])
    assert fit.data_info["nobs"] == 375
    np.testing.assert_allclose(fit.params, ref.params, atol=1e-10)


def test_bad_requests(data):
    with pytest.raises(MethodIncompatibility):
        sp.mvprobit(["y1 ~ x"], data)
    with pytest.raises(MethodIncompatibility, match="0/1"):
        sp.mvprobit(["y1 ~ x", "g ~ x"], data)
    with pytest.raises(ColumnNotFound):
        sp.mvprobit(["y1 ~ x", "y2 ~ x"], data, cluster="nope")
    with pytest.raises(MethodIncompatibility):
        sp.mvprobit(["y1 ~ x", "y2 ~ x"], data, vce="hac")
