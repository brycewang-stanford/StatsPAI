"""Every kernel, the higher kernel orders, cubic local polynomials and the
corrected-AIC bandwidths of the nonparametric family, against R.

R ``np`` has the Gaussian, Epanechnikov and uniform kernels, at orders 2 to 8:
the orders, the cubic regression and ``cv.aic`` are compared with it. For the
other kernels the generator takes the kernel values from ``evmix::kdz``, does
every local regression by R's weighted least squares and solves the quadratic
programs with ``quadprog``; the semiparametric estimates and test statistics are
then written out from their definitions. Reference values:
``_fixtures/_generate_option_values_np_R.R``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

HERE = Path(__file__).parent / "_fixtures"
R = json.loads((HERE / "option_values_np_R.json").read_text(encoding="utf-8"))
K = R["kernel"]
ALL = sorted(K)
kernels = pytest.mark.parametrize("kernel", ALL)
degrees = pytest.mark.parametrize("degree", [0, 1])


@pytest.fixture(scope="module")
def d():
    out = pd.read_csv(HERE / "np_semi_data.csv")
    return out.assign(u=out["g"] % 3)


def close(got, want, rtol=1e-8, atol=1e-10):
    np.testing.assert_allclose(
        np.asarray(got, dtype=float), np.asarray(want, dtype=float), rtol, atol
    )


def wide(kernel):
    """Compact kernels on [-1, 1] get a wider window."""
    return 1.0 if kernel in ("gaussian", "epan") else 2.2003


def scaled(kernel, *h):
    return [v * wide(kernel) for v in h]


# -- np itself -------------------------------------------------------------
@pytest.mark.parametrize("order", [6, 8])
@pytest.mark.parametrize("kernel", ["gaussian", "epan"])
def test_orders_six_and_eight(d, kernel, order):
    want = R["order"][
        {"gaussian": "gaussian", "epan": "epanechnikov"}[kernel] + str(order)
    ]
    kw = dict(kernel=kernel, order=order)
    for degree, rt in ((0, "lc"), (1, "ll")):
        r = sp.npregress(d, "y", ["a", "w"], degree=degree, bandwidth=[4, 4.5], **kw)
        close(r.fitted, want[rt], 1e-7)
    close(sp.npdensity(d, ["a", "z"], bandwidth=[1.5, 1.6], **kw).density, want["den"])
    h = {"y": 1.6, "a": 4.1, "w": 4.3}
    close(sp.npcdensity(d, "y", ["a", "w"], bandwidth=h, **kw).density, want["cden"])


def test_cubic_local_polynomial(d):
    r = sp.npregress(d, "y", "z", degree=3, bandwidth=0.6)
    close(r.fitted, R["cubic"]["fit"], 1e-7)
    close(np.asarray(r.gradients).ravel(), R["cubic"]["grad"], 1e-7)


@pytest.mark.parametrize("rt, degree", [("lc", 0), ("ll", 1)])
def test_corrected_aic_bandwidths_of_the_partially_linear_model(d, rt, degree):
    want = R["plreg_aicc"][rt]
    r = sp.semipar(d, "y", ["a", "w"], "z", degree=degree, bandwidth="aicc")
    got = r.bandwidths.loc[["y", "a", "w"], "z"].to_numpy()
    # 'a' does not depend on z: any large bandwidth gives the same regression
    close(got[[0, 2]], [want["bw"][0], want["bw"][2]], 1e-6)
    assert min(got[1], want["bw"][1]) > 100
    close(r.params, want["coef"], 1e-6)


def test_corrected_aic_bandwidth_of_smooth_coefficients(d):
    r = sp.smooth_coef(d, "y", ["a", "w"], "z", bandwidth="aicc")
    close([r.bandwidths["z"], r.criterion], R["smooth_coef_aicc"], 1e-6)


# -- estimators at a fixed bandwidth, every kernel ----------------------------
@kernels
@degrees
def test_semipar(d, kernel, degree):
    want = K[kernel]["semipar"][f"d{degree}"]
    h = dict(zip(["y", "a", "w"], scaled(kernel, 0.5, 0.6, 0.7)))
    kw = dict(bandwidth=h, degree=degree, kernel=kernel)
    r = sp.semipar(d, "y", ["a", "w"], "z", **kw)
    close(r.params, want["b"])
    close(r.std_errors, want["se"])
    close(r.g, want["g"])
    r = sp.semipar(d, "y", ["a", "w"], "z", vce="cluster", cluster="g", **kw)
    close(r.std_errors, want["cl"])


@kernels
@degrees
@pytest.mark.parametrize("intercept", [True, False])
def test_smooth_coef(d, kernel, degree, intercept):
    want = K[kernel]["smooth_coef"][f"d{degree}" + ("" if intercept else "_noint")]
    kw = dict(degree=degree, kernel=kernel, intercept=intercept)
    h = scaled(kernel, 0.75)[0]
    r = sp.smooth_coef(d, "y", ["a", "w"], "z", bandwidth=h, **kw)
    close(r.coefficients, want["coef"])
    close(r.fitted, want["fit"])
    close(r.edf, want["edf"])


@kernels
def test_npadditive(d, kernel):
    want = K[kernel]["additive"]
    h, first = scaled(kernel, 0.8, 0.7), scaled(kernel, 1.1, 1.0)
    for degree in (0, 1):
        r = sp.npadditive(d, "y", ["a", "z"], bandwidth=h, degree=degree, kernel=kernel)
        close(r.components, want[f"backfitting_d{degree}"], 1e-7, 1e-9)
    kw = dict(bandwidth=h, bandwidth_first=first, kernel=kernel)
    r = sp.npadditive(d, "y", ["a", "z"], method="two-step", degree=1, **kw)
    close(r.components, want["two_step_d1"])
    if "integration_d0" in want:
        r = sp.npadditive(d, "y", ["a", "z"], method="integration", degree=0, **kw)
        close(r.components, want["integration_d0"])


@kernels
def test_npregress_and_densities(d, kernel):
    want = K[kernel]
    hx = scaled(kernel, 1.6, 1.8)
    r = sp.npregress(d, "y", ["a", "w"], bandwidth=hx, degree=1, kernel=kernel)
    close(r.fitted, want["reg1"])
    h = scaled(kernel, 0.9, 0.8)
    close(sp.npdensity(d, ["a", "z"], bandwidth=h, kernel=kernel).density, want["den"])
    h = dict(zip(["y", "a", "w"], [wide(kernel), *hx]))
    r = sp.npcdensity(d, "y", ["a", "w"], bandwidth=h, kernel=kernel)
    close(r.density, want["cden"])


@pytest.mark.parametrize("kernel", sorted(k for k in ALL if "index" in K[k]))
def test_single_index(d, kernel):
    want = K[kernel]["index"]
    r = sp.single_index(
        d,
        "s",
        ["a", "b", "w"],
        bandwidth=want["h"],
        kernel=kernel,
        start=want["b"],
        n_starts=1,
    )
    assert r.diagnostics["Criterion"] <= want["value"] * (1 + 1e-12)
    close(r.params, want["b"], 1e-6)


@pytest.mark.parametrize("how", ["weights", "response"])
@pytest.mark.parametrize("kernel", sorted(k for k in ALL if "shape" in K[k]))
def test_npshape(d, kernel, how):
    want = K[kernel]["shape"]
    kw = dict(bandwidth=scaled(kernel, 0.5)[0], points=25, kernel=kernel, adjust=how)
    done = 0
    for shape in ("decreasing", "increasing", "concave", "convex"):
        if f"{shape}_{how}" in want:
            r = sp.npshape(d, "m", "z", shape, **kw)
            close(r.fitted, want[f"{shape}_{how}"], 1e-6, 1e-7)
            done += 1
    lo, hi = want["limits"]
    r = sp.npshape(d, "m", "z", None, lower=lo, upper=hi, **kw)
    close(r.fitted, want[f"bounds_{how}"], 1e-6, 1e-7)
    assert done


# -- tests ----------------------------------------------------------------
@kernels
def test_specification_tests(d, kernel):
    want = K[kernel]
    hx = scaled(kernel, 1.6, 1.8)
    kw = dict(bandwidth=hx, n_boot=9, kernel=kernel)
    r = sp.npspec_test(d, "y ~ a + w", **kw)
    close([r.statistic, r.raw], want["liwang"])
    names = {"ullah": "ullah", "hh": "horowitz-hardle", "hm": "hardle-mammen"}
    for degree in (0, 1):
        ref = want["spec"][f"d{degree}"]
        ref = ref if isinstance(ref, dict) else dict(zip(names, ref))
        for key, method in names.items():
            r = sp.npspec_test(d, "y ~ a + w", method=method, degree=degree, **kw)
            close(r.statistic, ref[key])
        r = sp.nphet_test(d, "y", ["a", "w"], degree=degree, **kw)
        close([r.statistic, r.raw], want["het"][f"d{degree}"])
    r = sp.nphet_test(d, "y", ["a", "w"], mean="y ~ a + w", **kw)
    close([r.statistic, r.raw], want["het"]["lin"])


@kernels
def test_lavergne_vuong(d, kernel):
    hx = scaled(kernel, 1.6, 1.8)
    r = sp.npsig_test(
        d.head(18),
        "y",
        ["a", "w"],
        "a",
        method="lavergne-vuong",
        bandwidth=hx,
        bandwidth_null=hx[1],
        kernel=kernel,
        n_boot=0,
    )
    close(r.raw, K[kernel]["lv"])


@kernels
def test_independence_and_equality(d, kernel):
    want = K[kernel]
    h = scaled(kernel, 0.9, 0.8)
    r = sp.npindep_test(d.a, d.z, bandwidth=h, n_boot=0, kernel=kernel)
    close([r.statistic, r.raw], want["indep"])
    kw = dict(bandwidth=h[0], kernel=kernel)
    r = sp.npdeneq_test(d.a, d.b, n_boot=0, **kw)
    close([r.statistic, r.raw], want["deneq"])
    r = sp.npdeneq_test(d.a, d.b, statistic="entropy", n_boot=9, **kw)
    close(r.statistic, want["deneq_entropy"], 1e-6)
