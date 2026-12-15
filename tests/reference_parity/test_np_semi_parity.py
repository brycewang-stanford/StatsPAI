"""Nonparametric tests, semiparametric models, sieve and triangular IV,
panel smoothers and shape constraints against R and Stata.

References (versions in the fixtures): R ``np`` 0.70-5, ``multimode`` 1.5,
``npiv`` 0.1.3, ``quadprog`` 1.5-8, ``stats::isoreg``; SSC ``semipar`` and
``sls`` in Stata 18; the definitions of Henderson, Carroll and Li (2008),
Lin and Carroll (2000) and Su and Ullah (2008) written in base R. Generators:
``_fixtures/_generate_np_semi.R`` and ``.do``.

At given bandwidths the estimators are closed forms and agree to rounding.
The looser tolerances are those of the references' numerical searches: the
bisection of ``bw.crit``, the simplex search of ``npindexbw`` and
``npscoefbw``, the derivative differences in ``sp.npshape``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

HERE = Path(__file__).parent / "_fixtures"


@pytest.fixture(scope="module")
def d():
    return pd.read_csv(HERE / "np_semi_data.csv")


@pytest.fixture(scope="module")
def R():
    return json.loads((HERE / "np_semi_r.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def S():
    return json.loads((HERE / "np_semi_stata.json").read_text(encoding="utf-8"))


def close(a, b, rtol):
    np.testing.assert_allclose(np.asarray(a, float), np.asarray(b, float), rtol=rtol)


# -- tests ------------------------------------------------------------------
def test_equality_of_densities_npdeneqtest(d, R):
    r = sp.npdeneq_test(d.a, d.b, bandwidth=0.4, n_boot=19)
    close([r.raw, r.statistic], [R["deneq"]["In"], R["deneq"]["Tn"]], 1e-11)


def test_critical_bandwidths_multimode(d, R):
    for k, want in enumerate(R["crit"]):
        got = sp.silverman_test(d.z, modes=k + 1, n_boot=19).statistic
        # bw.crit stops its bisection within 1e-5 of the support
        assert got == pytest.approx(want, abs=1e-5)


def test_functional_form_npcmstest(d, R):
    c = R["cms"]
    r = sp.npspec_test(d, "y ~ a + w", bandwidth=c["bw"], n_boot=19)
    n = 80  # npcmstest divides by n^2 where the U-statistic has n (n - 1)
    close(r.raw * (n - 1) / n, c["In"], 1e-10)
    close(r.statistic * np.sqrt((n - 1) / n), c["Jn"], 1e-10)


@pytest.mark.parametrize("degree, key", [(0, "lc"), (1, "ll")])
def test_significance_npsigtest(d, R, degree, key):
    for v, want in zip(("a", "w"), R["sig"][key]):
        r = sp.npsig_test(
            d,
            "y",
            ["a", "w"],
            v,
            degree=degree,
            bandwidth=[0.5, 0.7],
            pivot=False,
            n_boot=19,
        )
        close(r.raw, want, 1e-11)


# -- partially linear ----------------------------------------------------------
@pytest.mark.parametrize(
    "k, options",
    [
        (1, {}),
        (2, {"vce": "robust"}),
        (3, {"cluster": "g"}),
        (4, {"degree": 0}),
        (5, {"kernel": "epan"}),
    ],
)
def test_semipar_stata(d, S, k, options):
    r = sp.semipar(d, "y", ["a", "w"], "z", bandwidth="stata", **options)
    close(np.r_[r.params, r.std_errors], S[f"semipar{k}"], 1e-10)


@pytest.mark.parametrize("degree, key", [(0, "lc"), (1, "ll")])
def test_semipar_npplreg(d, R, degree, key):
    bw = {"y": 0.3, "a": 0.4, "w": 0.5}
    r = sp.semipar(d, "y", ["a", "w"], "z", degree=degree, bandwidth=bw)
    close(r.params, R["plreg"][key], 1e-11)


def test_smooth_coefficients_npscoef(d, R):
    r = sp.smooth_coef(d, "y", ["a", "w"], "z", bandwidth=0.35)
    close(r.coefficients[:5], R["scoef"]["coef"], 1e-11)
    close(r.fitted[:5], R["scoef"]["fitted"], 1e-11)
    r = sp.smooth_coef(d, "y", ["a", "w"], "z")
    assert r.bandwidths["z"] == pytest.approx(R["scoef"]["cv_bw"], rel=1e-6)
    assert r.criterion == pytest.approx(R["scoef"]["cv_value"], rel=1e-12)


def test_ichimura_npindex(d, R):
    q = R["index"]["ichimura"]
    r = sp.single_index(d, "s", ["a", "b", "w"])
    assert r.diagnostics["Criterion"] == pytest.approx(q["value"], rel=1e-12)
    close(np.r_[r.params, r.bandwidth], [*q["beta"], q["bw"]], 1e-6)
    close(r.vcov(), q["vcov"], 1e-6)
    close(r.predict()[:5], q["fitted"], 1e-6)


def test_klein_spady_npindex(d, R):
    q = R["index"]["kleinspady"]
    r = sp.single_index(d, "k", ["a", "b", "w"], method="klein-spady")
    # not above the value npindexbw stops at
    assert r.diagnostics["Criterion"] <= q["value"] * (1 + 1e-12)
    close(np.r_[r.params, r.bandwidth], [*q["beta"], q["bw"]], 1e-6)


def test_ichimura_sls_stata(d, S):
    b1, b2, h, sse = S["sls"]
    r = sp.single_index(d, "s", ["a", "b", "w"], bandwidth=h)
    close(r.params, [b1, b2], 1e-8)
    assert 80 * r.diagnostics["Criterion"] == pytest.approx(sse, rel=1e-12)


# -- instrumental variables ------------------------------------------------------
@pytest.mark.parametrize(
    "key, k_d, k_z, basis",
    [
        ("poly34", 3, 4, "polynomial"),
        ("poly45", 4, 5, "polynomial"),
        ("spline", 4, 6, "bspline"),
    ],
)
def test_sieve_npiv(d, R, key, k_d, k_z, basis):
    grid = [0.1, 0.3, 0.5, 0.7, 0.9]
    r = sp.iv.npiv("h", "d", "inst", data=d, k_d=k_d, k_z=k_z, basis=basis, d_grid=grid)
    close(r.h_values, R["npiv"][key]["h"], 1e-8)
    close(r.h_se, R["npiv"][key]["se"], 1e-8)


def test_triangular_local_polynomial_definition(d, R):
    r = sp.npiv_cf(
        d,
        "h",
        "d",
        "inst",
        exog="b",
        method="local",
        bandwidth=[0.2, 1],
        bandwidth_first=[0.3, 1],
        at=pd.DataFrame({"d": [0.4, 0.7], "b": [0, 0.5]}),
    )
    close(r.estimate[["g", "dg_d"]], R["triangular"], 1e-10)


# -- panel and shape ---------------------------------------------------------------
@pytest.mark.parametrize("method", ["pooled", "re", "fe"])
def test_panel_smoothers_definition(d, R, method):
    r = sp.nppanel(
        d,
        "p",
        ["a", "z"],
        id="g",
        method=method,
        bandwidth=[0.8, 0.6],
        variance_components=(0.9, 0.1),
    )
    close(np.c_[r.fitted, r.gradient][:5], R["panel"][method], 1e-10)


def test_shape_constraints_quadprog(d, R):
    q = R["shape"]
    kw = dict(bandwidth=0.15, degree=0, points=60)
    r = sp.npshape(d, "m", "z", "increasing", **kw)
    close(r.weights, q["weights"], 1e-7)
    close(r.distance, q["distance"], 1e-6)
    close(r.predict(pd.DataFrame({"z": [0.5, 1.5, 2.5]})), q["curve"], 1e-8)
    r = sp.npshape(d, "m", "z", "increasing", adjust="response", **kw)
    np.testing.assert_allclose(r.weights, q["shifts"], atol=1e-8)
    close(r.distance, q["shift_distance"], 1e-6)


def test_isotonic_isoreg(d, R):
    r = sp.isotonic(d, "m", "z")
    close(
        r.fitted.to_numpy()[np.argsort(d.z, kind="stable")], R["shape"]["isoreg"], 1e-12
    )
