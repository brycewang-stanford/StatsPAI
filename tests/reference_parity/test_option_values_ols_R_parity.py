"""Covariance types of the regression-based effect tools, the forest
calibration test, network regressions without an intercept and modularity with
a resolution, against R.

References (``_fixtures/_generate_option_values_ols_R.R``): ``lm`` with
``sandwich::vcovHC``, ``grf::test_calibration(vcov.type=)``, ``sna::netlm`` /
``netlogit(intercept = FALSE)`` and ``igraph``. The proxies, propensities and
forest predictions are columns of the shared file, so nothing here is random.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "option_values_ols_R.json").read_text(encoding="utf-8"))
KINDS = ["nonrobust", "hc0", "hc1", "hc2", "hc3"]
TOL = 1e-9


def close(got, want, tol=TOL):
    np.testing.assert_allclose(
        np.asarray(got, float).ravel(), np.asarray(want, float).ravel(), rtol=tol
    )


@pytest.fixture(scope="module")
def d():
    return pd.read_csv(FX / "option_values_ols.csv")


@pytest.mark.parametrize("kind", KINDS + ["robust"])
def test_subgroup_analysis(d, kind):
    ref = R["subgroup"]["hc1" if kind == "robust" else kind]
    out = sp.subgroup_analysis(d, "y ~ t + x1 + x2", "t", {"g": "g"}, robust=kind)
    close(out.results_df["estimate"], ref["coef"])
    close(out.results_df["se"], ref["se"])
    close(out.het_tests["g"]["chi2"], ref["chi2"])


@pytest.mark.parametrize("kind", KINDS)
def test_ancova(d, kind):
    out = sp.ancova(d, "y", "t", ["x1", "x2"], robust=kind)
    close([out.estimate, out.se], [R["ancova"][kind][k] for k in ("coef", "se")])


@pytest.mark.parametrize("kind", KINDS)
def test_blp_and_sorted_groups(d, kind):
    vce = "const" if kind == "nonrobust" else kind.upper()
    where = dict(y="y", treat="t", covariates=["x1", "x2"], propensity="p")
    where |= dict(baseline="b", vce=vce)
    blp = sp.blp_test(d["s"].to_numpy(), d, **where)
    ref = R["blp"][kind]
    close([blp["beta1"], blp["beta2"]], ref["coef"])
    close([blp["beta1_se"], blp["beta2_se"]], ref["se"])
    gates = sp.gate_test(d["s"].to_numpy(), d, by="cate", **where)
    ref = R["gates"][kind]
    close(gates["gate_table"]["gate"], ref["coef"])
    close(gates["gate_table"]["se"], ref["se"])
    close(gates["top_vs_bottom_diff"], ref["top"])
    close(gates["top_vs_bottom_se"], ref["top_se"])
    close(gates["omnibus_stat"], ref["wald"])


@pytest.mark.parametrize("vce", ["HC0", "HC1", "HC2", "HC3"])
def test_forest_calibration(d, vce):
    out = sp.grf_calibration(
        Y=d.y.to_numpy(),
        W=d.t.to_numpy(),
        Y_hat=d.yhat.to_numpy(),
        W_hat=d.what.to_numpy(),
        tau_hat=d.tau.to_numpy(),
        vce=vce,
    )
    ref = R["calibration"][vce]
    close(out["coef"], ref["coef"])
    close(out["se"], ref["se"])


@pytest.mark.parametrize("se,kind", [("robust", "hc1"), ("classical", "nonrobust")])
def test_spec_curve(d, se, kind):
    out = sp.spec_curve(d, "y", "t", controls=[["x1", "x2"]], se_types=[se])
    row = out.results_df.iloc[0]
    close([row["estimate"], row["se"]], [R["ancova"][kind][k] for k in ("coef", "se")])


def _mat(name):
    return np.loadtxt(FX / f"network_qap_{name}.csv", delimiter=",")


def _low(m):
    m = np.tril(m, -1)
    return m + m.T


def test_network_regressions_without_an_intercept():
    Y, Yb, X = _mat("Y"), _mat("Yb"), [_mat("X1"), _mat("X2")]
    U = [_low(x) for x in X]
    o = dict(nperm=2, seed=0)

    def coef(f, *a, **k):
        return f(*a, **o, **k).coefficients["coef"]

    raw = dict(directed=True, intercept=False)
    close(coef(sp.netlm, Y, X, **raw), R["netlm_noint"])
    close(coef(sp.netlogit, Yb, X, **raw), R["netlogit_noint"])
    und = dict(directed=False, intercept=False)
    close(coef(sp.netlm, _low(Y), U, **und), R["netlm_noint_graph"])
    close(coef(sp.netlogit, _low(Yb), U, **und), R["netlogit_noint_graph"])
    close(coef(sp.netlogit, _low(Yb), U, directed=False), R["netlogit_graph"])


@pytest.mark.parametrize("tag", ["und", "dir"])
def test_dyadic_regression_without_an_intercept(tag):
    z = pd.read_csv(FX / f"network_dyad_{tag}.csv")
    out = sp.dyadic_regression(z, "y", ["x"], "i", "j", intercept=False).coefficients
    ref = R[f"dyadic_{tag}"]
    close(out[["coef", "se_dyadic"]], [ref["coef"], ref["se"]])


@pytest.mark.parametrize("resolution", ["0.5", "2"])
def test_modularity_resolution(resolution):
    g, r = sp.karate_club(), float(resolution)
    half = np.where(np.arange(34) < 17, 1, 2)
    close(sp.network_modularity(g, half, resolution=r), R["modularity"][resolution])
    best = max(
        sp.network_modularity(
            g, sp.community_detection(g, resolution=r, seed=s).membership, r
        )
        for s in range(30)
    )
    close(best, R["louvain"][resolution])
