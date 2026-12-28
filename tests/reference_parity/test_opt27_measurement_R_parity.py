"""Options of the measurement-error estimators against R and Stata.

SIMEX: prior weights through R simex 1.8, and the robust covariance of each
naive fit composed with sandwich (simex has only the model-based one; the
composed loop gives simex's numbers with that). Both sides use the committed
draws of ``test_simex_r_parity.py``. Generator:
``_fixtures/_generate_opt27_simex.R``.
"""

import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

FX = Path(__file__).parent / "_fixtures"
MODULE = importlib.import_module("statspai.measurement_error.simex")
SIMEX = json.loads((FX / "opt27_simex_R.json").read_text(encoding="utf-8"))
OUTCOME = {"gaussian": "y", "logit": "d", "probit": "d", "poisson": "cnt"}


@pytest.fixture()
def simex_data(monkeypatch):
    draws = pd.read_csv(FX / "simex_det_draws.csv.gz").to_numpy(dtype=float)
    order = iter(range(draws.shape[1]))
    monkeypatch.setattr(
        MODULE, "_pseudo_errors", lambda rng, n, p: draws[:, next(order)].reshape(n, p)
    )
    d = pd.read_csv(FX / "simex_det_data.csv", encoding="utf-8")
    return d.join(pd.read_csv(FX / "opt27_simex_weights.csv", encoding="utf-8"))


@pytest.mark.parametrize("cell", [k for k in SIMEX if k != "versions"])
def test_simex_weights_and_robust_covariance(simex_data, cell):
    """``fw`` is zero in every fourth row: such a row is not an observation
    (``lm`` leaves it out of the residual degrees of freedom)."""
    family, weights = cell.split("_")[:2]
    fit = sp.simex(
        f"{OUTCOME[family]} ~ w + z",
        simex_data,
        error_sd={"w": 0.5},
        family=family,
        weights=None if weights == "one" else weights,
        vce="robust" if cell.endswith("hc0") else "ols",
        B=20,
    )
    np.testing.assert_allclose(fit.params, SIMEX[cell]["b"], rtol=1e-8)
    # an extrapolated variance is a difference of larger terms
    np.testing.assert_allclose(fit.std_errors, SIMEX[cell]["se"], rtol=1e-7)


def test_simex_zero_weight_is_the_same_as_leaving_the_row_out():
    """Without simulated error nothing is random: compare the two calls."""
    d = pd.read_csv(FX / "simex_det_data.csv", encoding="utf-8")
    d["fw"] = np.arange(len(d)) % 4.0
    kw = dict(error_sd={"w": 0.0}, weights="fw", B=2)
    a = sp.simex("y ~ w + z", d, **kw)
    b = sp.simex("y ~ w + z", d[d["fw"] > 0], **kw)
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-12)
    np.testing.assert_allclose(a.pvalues, b.pvalues, rtol=1e-9)
    assert a.data_info["nobs"] == b.data_info["nobs"]


@pytest.mark.parametrize("family", sorted(OUTCOME))
@pytest.mark.parametrize("variance", ["jackknife", "asymptotic"])
def test_simex_zero_weight_with_simulated_error(
    simex_data, monkeypatch, variance, family
):
    """The same with the simulated error, row by row the same on both sides.
    The asymptotic variance counted the rows of weight zero as well."""
    draws = pd.read_csv(FX / "simex_det_draws.csv.gz").to_numpy(dtype=float)
    keep = simex_data["fw"].to_numpy() > 0

    def fit(rows):
        order = iter(range(draws.shape[1]))
        monkeypatch.setattr(
            MODULE, "_pseudo_errors", lambda *_: draws[rows][:, [next(order)]]
        )
        kw = dict(error_sd={"w": 0.5}, weights="fw", B=20, variance=variance)
        data = simex_data[rows]
        return sp.simex(f"{OUTCOME[family]} ~ w + z", data, family=family, **kw)

    a, b = fit(np.ones(len(keep), dtype=bool)), fit(keep)
    np.testing.assert_allclose(a.params, b.params, rtol=1e-11)
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-11)


def test_simex_regressor_that_varies_in_dropped_rows_only(simex_data):
    d = simex_data.assign(k=(simex_data["fw"] == 0) * simex_data["z"])
    with pytest.raises(MethodIncompatibility, match="rows of positive weight"):
        sp.simex("y ~ w + z + k", d, error_sd={"w": 0.5}, weights="fw", B=2)


# ------------------------------------------------- latent regressor equation

MIS = json.loads((FX / "opt27_mismeasured_R.json").read_text(encoding="utf-8"))
ME = pd.read_csv(FX / "mismeasured.csv", encoding="utf-8")
SIDE = {"both": "z + v", "other": "v"}


def _in_se(fit, names, b, se):
    np.testing.assert_allclose(fit.params[names] / se, np.divide(b, se), atol=1e-6)
    np.testing.assert_allclose(fit.std_errors[names], se, rtol=1e-6)


@pytest.mark.parametrize("side", sorted(SIDE))
@pytest.mark.parametrize(
    "y, family", [("count", "poisson"), ("bin", "logit"), ("lin", "gaussian")]
)
def test_cme_covariates_of_the_latent_regressor(y, family, side):
    """The joint likelihood integrated in R (statmod nodes), with the latent
    regressor's equation holding ``v`` with and without ``z``. The Gaussian
    one is lavaan's (whose search stops up to 1e-5 standard errors short)."""
    ref = MIS["cme"][f"{y}_{side}"]
    names = [f"{y}:_cons", f"{y}:z", f"{y}:xt", "xt:_cons"]
    names += [f"xt:{c}" for c in SIDE[side].split(" + ")] + [
        "/var(e.xt)",
        "/var(error)",
    ]
    names += ["/var(e.lin)"] * (y == "lin")
    for kw, se in (
        ({"vce": "oim"}, "se"),
        ({"vce": "robust"}, "se_robust"),
        ({"vce": "cluster", "cluster": "g"}, "se_cluster"),
    ):
        fit = sp.cme(
            f"{y} ~ xt + z",
            ME,
            measurements={"xt": ["w1", "w2", "w3"]},
            covariates=SIDE[side],
            family=family,
            intpoints=25,
            **kw,
        )
        _in_se(fit, names, ref["b"], ref[se])
    np.testing.assert_allclose(fit.loglik, ref["ll"], rtol=1e-10)


def test_cme_search_ends_at_the_same_point():
    """A tighter stopping rule and more steps leave the estimate where it is."""
    kw = dict(measurements={"xt": ["w1", "w2", "w3"]}, family="logit")
    a = sp.cme("bin ~ xt + z", ME, **kw)
    b = sp.cme("bin ~ xt + z", ME, tol=1e-11, maxiter=2000, **kw)
    np.testing.assert_allclose(
        a.params / b.std_errors, b.params / b.std_errors, atol=1e-6
    )
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-6)


@pytest.mark.parametrize("y", sorted(MIS["qvf"]))
def test_qvf_naive_errors(y):
    """``glm`` on the fitted regressor of the first step, with its own errors."""
    families = {"lin": "gaussian", "count": "poisson", "bin": "logit", "pos": "gamma"}
    fit = sp.qvf(
        f"{'bin' if y == 'probit' else y} ~ w1 + z",
        ME,
        endog="w1",
        instruments=["w2", "v"],
        family=families.get(y, y),
        vce="naive",
    )
    ref = MIS["qvf"][y]
    names = [fit.params.index[0], "w1", "z"]
    np.testing.assert_allclose(fit.params[names], ref["b"], rtol=1e-8)
    np.testing.assert_allclose(fit.std_errors[names], ref["se"], rtol=1e-8)


def test_naive_errors_with_clusters_are_refused():
    """``cluster=`` used to be ignored there."""
    with pytest.raises(MethodIncompatibility, match="no clustered form"):
        sp.qvf(
            "lin ~ w1 + z",
            ME,
            endog="w1",
            instruments=["w2", "v"],
            vce="naive",
            cluster="g",
        )
    with pytest.raises(MethodIncompatibility, match="no clustered form"):
        sp.rcal(
            "lin ~ xt + z",
            ME,
            measurements={"xt": ["w1", "w2"]},
            vce="naive",
            cluster="g",
        )


# ---------------------------------------------------------- noisy covariates

NOISY = json.loads((FX / "opt27_noisy_R.json").read_text(encoding="utf-8"))["cells"]
TREAT = {"ATE": "d", "LATE": "d", "partially_linear_iv": "dose"}


@pytest.mark.filterwarnings("ignore::statspai.exceptions.AssumptionWarning")
@pytest.mark.parametrize("estimand", sorted({c["estimand"] for c in NOISY}))
def test_noisy_covariates_estimands(estimand):
    """No package has this estimator: the paper's steps written out in base R
    (missing covariates, own folds, with and without the constant, weights,
    two of six and all components)."""
    d = pd.read_csv(FX / "opt27_noisy.csv", encoding="utf-8")
    kw = dict(estimand=estimand, treat=TREAT.get(estimand, "dose"), folds="fold")
    if estimand in ("LATE", "partially_linear_iv"):
        kw["instrument"] = "u" if estimand == "LATE" else "iv"
    if estimand == "policy_effect":
        kw["policy"] = {"z3": 0.7, "z5": (0.5, -0.2), "dose": 1.0}
    cells = [c for c in NOISY if c["estimand"] == estimand]
    assert len(cells) == 8
    for c in cells:
        fit = sp.noisy_covariates(
            d,
            "y",
            covariates=[f"z{j}" for j in range(1, 7)],
            rank=c["rank"],
            add_constant=c["const"],
            weights="w" if c["weighted"] else None,
            **kw,
        )
        np.testing.assert_allclose([fit.estimate, fit.se], c["value"], rtol=1e-8)
