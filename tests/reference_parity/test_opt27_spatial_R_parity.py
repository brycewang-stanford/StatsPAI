"""Spatial estimators: ``vce=`` words, 2SLS without the lag, GWR criteria.

Reference: spatialreg 1.4-3 (``stsls``, ``gstsls``, ``GMerrorsar``), AER and
sandwich for the 2SLS without ``W y``, GWmodel 2.4-1 (``gwr.basic`` criteria and
its golden section ``gold``), ``_fixtures/_generate_opt27_spatial.R``. The weights
are an asymmetric four-nearest-neighbour matrix, the errors heteroskedastic.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "opt27_spatial_R.json").read_text(encoding="utf-8"))
F = "y ~ x1 + x2"
X = ["x1", "x2"]


@pytest.fixture(scope="module")
def d():
    return pd.read_csv(FX / "opt27_spatial.csv")


@pytest.fixture(scope="module")
def W():
    return np.loadtxt(FX / "opt27_spatial_W.csv", delimiter=",")


def _lag_model(fit, ref, rtol=1e-9):
    names = ["const", "x1", "x2"]
    assert ref["names"][1:] == ["(Intercept)", "x1", "x2"]
    got = [fit.params["rho"], *fit.params[names]]
    np.testing.assert_allclose(got, ref["b"], rtol=rtol)
    got = [fit.std_errors["rho"], *fit.std_errors[names]]
    np.testing.assert_allclose(got, ref["se"], rtol=rtol)


CASES = [
    ("nonrobust", dict(vce="nonrobust"), "FALSE"),
    ("robust", dict(vce="robust"), "TRUE"),
    ("het", dict(robust="het"), "TRUE"),
    ("n_k", dict(sig2n_k=True), "n_k"),
]


@pytest.mark.parametrize("name, how, key", CASES, ids=[c[0] for c in CASES])
def test_sar_gmm(d, W, name, how, key):
    how = {"sig2n_k": False, **how}
    _lag_model(sp.sar_gmm(W, d, F, w_lags=2, **how), R[f"stsls_{key}"], 1e-10)


@pytest.mark.parametrize("name, how, key", CASES, ids=[c[0] for c in CASES])
def test_sarar_gmm(d, W, name, how, key):
    fit = sp.sarar_gmm(W, d, F, **how)
    ref = R[f"gstsls_{key}"]
    # lambda: gstsls minimises with nlminb, we solve the moment equations
    assert fit.params["lambda"] == pytest.approx(ref["lambda"], rel=1e-7)
    _lag_model(fit, ref, 1e-8)


@pytest.mark.parametrize("vce", ["nonrobust", "robust"])
def test_sem_gmm(d, W, vce):
    fit = sp.sem_gmm(W, d, F, vce=vce)
    ref = R["gmerror" if vce == "nonrobust" else "gmerror_HC0"]
    names = ["const", "x1", "x2"]
    np.testing.assert_allclose(fit.params[names], ref["b"], rtol=1e-7)
    np.testing.assert_allclose(fit.std_errors[names], ref["se"], rtol=1e-7)
    assert fit.params["lambda"] == pytest.approx(R["gmerror"]["lambda"], rel=1e-6)


def test_the_standard_error_of_lambda_is_its_spread(d, W):
    """GMerrorsar's ``lambda.se`` is twice the spread of its own estimate.

    600 samples drawn in R from the i.i.d. model at lambda = 0.63: the
    estimates have standard deviation 0.112, the reported standard errors
    average 0.245. Ours is held to the spread (Monte Carlo error 3 percent).
    """
    sim = R["gmerror_simulation"]
    assert sim["mean_lambda_se"] / sim["sd_lambda"] > 2
    n = len(d)
    w = W / W.sum(axis=1, keepdims=True)
    inverse = np.linalg.inv(np.eye(n) - 0.63 * w)
    rng = np.random.default_rng(1)
    ses = []
    for _ in range(150):
        y = 1.3 + 1.4 * d["x1"] - 0.23 * d["x2"] + inverse @ rng.standard_normal(n)
        ses.append(sp.sem_gmm(W, d.assign(y=y), F).std_errors["lambda"])
    assert np.mean(ses) == pytest.approx(sim["sd_lambda"], rel=0.15)


@pytest.mark.parametrize("fn", ["sem_gmm", "sar_gmm", "sarar_gmm"])
def test_other_words_are_refused(d, W, fn):
    for word in ("kp", "gs2sls"):
        with pytest.raises(sp.MethodIncompatibility, match="robust"):
            getattr(sp, fn)(W, d, F, robust=word)


def test_2sls_without_the_spatial_lag(d, W):
    """``include_WY=False``: W X and W^2 X are still instruments for d1."""
    fit = sp.spatial_iv(d, "yiv", ["d1"], X, W, instruments=["z"], include_WY=False)
    ref = R["iv_nolag"]
    t = fit.coefficients
    names = [n.replace("(Intercept)", "Intercept") for n in ref["names"]]
    t = t.assign(variable=t.variable.str.strip("()")).set_index("variable").loc[names]
    np.testing.assert_allclose(t["coef"], ref["b"], rtol=1e-10)
    np.testing.assert_allclose(t["se"], ref["HC0"], rtol=1e-10)


@pytest.mark.parametrize("key", list(R["gwr"]))
def test_gwr_criteria_and_the_bandwidth_they_choose(d, key):
    kernel, how = key.split(".")
    ref = R["gwr"][key]
    args = (d[["u", "v"]].to_numpy(), d.y.to_numpy(), d[X].to_numpy())
    fixed = how == "fixed"
    fit = sp.gwr(*args, bw=ref["bw"], kernel=kernel, fixed=fixed)
    for name in ("AIC", "BIC", "AICc"):
        assert getattr(fit, name.lower()) == pytest.approx(ref[name], rel=1e-10)
        bw = sp.gwr_bandwidth(
            *args,
            kernel=kernel,
            fixed=fixed,
            criterion=name,
            bw_min=25 if fixed else 20,
        )
        assert bw == pytest.approx(ref[f"best_{name}"], rel=1e-9)


@pytest.mark.parametrize("model", ["sar", "sdm", "sem", "sem_gmm"])
def test_a_collinear_regressor_is_omitted(d, W, model):
    """x3 = 2 x1 - 3: X'X was inverted with it, so the slopes were noise.

    The spatial parameter moved as well. spatialreg's likelihood fits drop the "aliased" column.
    """
    ref = R["collinear"][model]
    d = d.assign(x3=2 * d["x1"] - 3)
    with pytest.warns(UserWarning, match="x3 omitted because of collinearity"):
        fit = getattr(sp, model)(W, d, "y ~ x1 + x2 + x3")
    names = [
        {"(Intercept)": "const"}.get(n, n.replace("lag.", "W_")) for n in ref["names"]
    ]
    par = "rho" if model in ("sar", "sdm") else "lambda"
    assert list(fit.params.index) == names + [par]
    # spatialreg finds rho with optimize(), good to 1e-8 of its width
    np.testing.assert_allclose(fit.params[names], ref["b"], rtol=1e-6)
    np.testing.assert_allclose(fit.std_errors[names], ref["se"], rtol=1e-6)
    assert fit.params[par] == pytest.approx(ref["par"], rel=1e-6)
    if "par_se" in ref:
        assert fit.std_errors[par] == pytest.approx(ref["par_se"], rel=1e-6)


def test_a_lag_that_is_a_combination_of_the_rest_is_refused(d, W):
    d = d.assign(west=(np.arange(len(d)) % 2).astype(float))
    ring = np.zeros_like(W)
    n = len(d)
    ring[np.arange(n), (np.arange(n) + 1) % n] = 1.0  # W west = 1 - west
    for name in ("sdm", "slx"):
        with pytest.raises(sp.NumericalInstability, match="X and WX are collinear"):
            getattr(sp, name)(ring, d, "y ~ x1 + west")


@pytest.mark.parametrize("effects", ["fe", "twoways", "re", "pooled"])
def test_a_collinear_regressor_in_a_spatial_panel(effects):
    """The remaining model is the one without the column, slope by slope."""
    rng = np.random.default_rng(27)
    n, periods = 20, 6
    p = pd.DataFrame(
        {
            "id": np.repeat(np.arange(n), periods),
            "t": np.tile(np.arange(periods), n),
            "x": rng.normal(size=n * periods),
            "z": rng.normal(size=n * periods),
        }
    )
    p["y"] = 1 + p.x - 0.5 * p.z + rng.normal(size=len(p)) + p.id / n
    p["x2"] = 2 * p.x - 3
    p["xu"] = p.x + p.id  # another regressor plus a unit constant
    w = np.zeros((n, n))
    w[np.arange(n), (np.arange(n) + 1) % n] = 1.0
    w[np.arange(n), (np.arange(n) + 3) % n] = 1.0
    how = dict(entity="id", time="t", W=w, model="sar", effects=effects)
    with pytest.warns(UserWarning, match="x2 omitted because of collinearity"):
        fit = sp.spatial_panel(p, "y ~ x + z + x2", **how)
    alone = sp.spatial_panel(p, "y ~ x + z", **how)
    np.testing.assert_allclose(fit.params, alone.params, rtol=1e-10)
    np.testing.assert_allclose(fit.std_errors, alone.std_errors, rtol=1e-10)
    if effects in ("fe", "twoways"):
        with pytest.raises(sp.MethodIncompatibility, match="fixed effects are rem"):
            sp.spatial_panel(p, "y ~ x + xu", **how)


def test_moran_under_a_constant_risk(W):
    """The statistic is Moran's I; its null moments are simulated.

    R draws 20,000 and we draw 20,000 Poisson samples: the means agree within
    four Monte Carlo standard errors of the difference, the variances within
    four of theirs (relative error sqrt(2 / 20000) each).
    """
    ref = R["moran_population"]
    w = sp.W({i: list(np.flatnonzero(row)) for i, row in enumerate(W)})
    w.transform = "R"
    how = dict(permutations=20000, seed=1, two_tailed=False)
    fit = sp.moran(ref["cases"], w, population=ref["population"], **how)
    assert fit.I == pytest.approx(ref["I"], rel=1e-12)
    assert fit.I == pytest.approx(sp.moran(ref["cases"], w).I, rel=1e-14)
    noise = np.sqrt(2 * ref["var"] / 20000)
    assert abs(fit.expectation - ref["mean"]) < 4 * noise
    assert fit.variance == pytest.approx(ref["var"], rel=4 * np.sqrt(4 / 20000))
    p = ref["p_upper"]
    assert abs(fit.p_sim - p) < 4 * np.sqrt(2 * p * (1 - p) / 20000) + 1e-4


def test_spatial_did_coordinates_by_name():
    """``lat=`` and ``lon=`` are the pair ``coords=``, compared with
    conleyreg in ``test_dec20_spatial_R_parity.py``."""
    rng = np.random.default_rng(8)
    n, periods = 25, 5
    d = pd.DataFrame({"i": np.repeat(np.arange(n), periods)})
    d["t"] = np.tile(np.arange(periods), n)
    d["la"] = np.repeat(rng.uniform(40, 42, n), periods)
    d["lo"] = np.repeat(rng.uniform(-3, 0, n), periods)
    d["d"] = ((d["i"] % 3 == 0) & (d["t"] >= 2)).astype(int)
    d["y"] = d["d"] + rng.normal(size=len(d)) + 0.1 * d["t"]
    w = np.zeros((n, n))
    w[np.arange(n), (np.arange(n) + 1) % n] = 1.0
    how = dict(y="y", treat="d", unit="i", time="t", W=w, se_type="conley")
    how["conley_cutoff"] = 90.0
    pair = sp.spatial_did(d, coords=("la", "lo"), **how)
    name = sp.spatial_did(d, lat="la", lon="lo", **how)
    assert name.se_direct == pair.se_direct and name.se_spillover == pair.se_spillover
    far = sp.spatial_did(d, lat="la", lon="lo", **{**how, "conley_cutoff": 20.0})
    assert far.se_direct != pair.se_direct
