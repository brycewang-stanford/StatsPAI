"""Rates, correlograms, residual Moran tests and error models against R.

Fixture: ``_fixtures/_generate_spatial_rates_esda_R.R`` (spdep 1.4.2,
spatialreg 1.4.3, DCluster 0.2.10, R 4.5.2) on ``spData::nc.sids`` (two
counties without neighbours) and ``spData::columbus``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures" / "spatial_rates_esda_R.json"
R = json.loads(FIX.read_text(encoding="utf-8"))
NC, COL = R["nc"], R["columbus"]
FORMULA = "CRIME ~ INC + HOVAL"


def _num(values):
    return np.array(
        [np.nan if v in (None, "NaN", "NA") else float(v) for v in values], dtype=float
    )


def _nc_w(transform="O"):
    w = sp.W(dict(enumerate(NC["nb"])))
    w.transform = transform
    return w


@pytest.fixture(scope="module")
def columbus():
    df = pd.DataFrame({k: COL[k] for k in ("CRIME", "INC", "HOVAL")})
    W = np.zeros((49, 49))
    for i, nb in enumerate(COL["nb"]):
        W[i, nb] = 1.0
    df["w"] = df["HOVAL"] / 10
    df["nn"] = W.sum(axis=1)
    X = np.column_stack([np.ones(49), df["INC"], df["HOVAL"]])
    e = df["CRIME"] - X @ np.linalg.lstsq(X, df["CRIME"], rcond=None)[0]
    return {"df": df, "W": W, "X": X, "e": np.asarray(e)}


# ------------------------------------------------------------------ rates


def test_global_rates_match_EBest():
    for key, cases, fam in (
        ("EBest_poisson", NC["cases"], "poisson"),
        ("EBest_binomial", NC["nw"], "binomial"),
    ):
        res = sp.eb_rates(cases, NC["pop"], family=fam)
        np.testing.assert_allclose(res.eb, R[key]["est"], rtol=1e-12)
        assert res.parameters["mean"] == pytest.approx(R[key]["m"], rel=1e-12)
    assert sp.eb_rates(NC["cases"], NC["pop"]).parameters["variance"] == (
        pytest.approx(R["EBest_poisson"]["a"], rel=1e-10)
    )


@pytest.mark.parametrize(
    "key, convention", [("EBlocal", "marshall"), ("EBlocal_geoda", "geoda")]
)
def test_local_rates_match_EBlocal(key, convention):
    res = sp.eb_rates(
        NC["cases"], NC["pop"], w=_nc_w(), method="local", convention=convention
    )
    ref = _num(R[key]["est"])
    ok = np.isfinite(ref)
    assert ok.sum() == 98
    np.testing.assert_allclose(res.eb[ok], ref[ok], rtol=1e-12, atol=1e-18)
    np.testing.assert_allclose(
        res.parameters["variance"], _num(R[key]["a"]), rtol=1e-9, atol=1e-18
    )
    # R divides 0 by 0 where the whole neighbourhood has no case
    np.testing.assert_array_equal(res.eb[~ok], 0.0)


def test_probability_map_matches_probmap():
    tab = sp.eb_rates(NC["cases"], NC["pop"]).table
    ref = R["probmap"]
    np.testing.assert_allclose(tab["raw"], ref["raw"], rtol=1e-13)
    np.testing.assert_allclose(tab["expected"], ref["exp"], rtol=1e-12)
    np.testing.assert_allclose(100 * tab["relative_risk"], ref["rr"], rtol=1e-12)
    # two implementations of the incomplete gamma function; d log p / d log E
    # is of the order n - E, so rounding in E is amplified in the far tail
    np.testing.assert_allclose(tab["p_lower"], ref["less"], rtol=1e-10)
    np.testing.assert_allclose(tab["p_upper"], ref["greater"], rtol=1e-10)


def test_clayton_kaldor_models_match_DCluster():
    gam = sp.eb_rates(NC["cases"], NC["pop"], method="gamma")
    assert gam.parameters["nu"] == pytest.approx(R["gamma"]["nu"], rel=1e-9)
    assert gam.parameters["alpha"] == pytest.approx(R["gamma"]["alpha"], rel=1e-9)
    np.testing.assert_allclose(
        gam.table["eb_relative_risk"], R["gamma"]["est"], rtol=1e-10
    )
    ln = sp.eb_rates(NC["cases"], NC["pop"], method="lognormal")
    assert ln.parameters["sigma2"] == pytest.approx(R["lognormal"]["sigma2"], rel=1e-9)
    np.testing.assert_allclose(
        np.log(ln.table["eb_relative_risk"]), R["lognormal"]["est"], atol=1e-9
    )


@pytest.mark.parametrize("style, transform", [("B", "B"), ("W", "R")])
def test_eb_moran_matches_EBImoran(style, transform):
    ref = R[f"EBI_{style}"]
    w = _nc_w(transform)
    res = sp.eb_moran(NC["cases"], NC["pop"], w, permutations=19999, seed=1)
    assert res.value == pytest.approx(ref["I"], rel=1e-12)
    np.testing.assert_allclose(res.extras["z"], ref["z"], rtol=1e-12)
    # both p-values are Monte Carlo (R: 99999 draws); 4 standard errors
    se = np.sqrt(ref["p"] * (1 - ref["p"]) / 19999)
    assert abs(res.p_sim - ref["p"]) < 4 * se + 1e-4
    paper = sp.eb_moran(NC["cases"], NC["pop"], w, permutations=0, center=False)
    assert paper.value == pytest.approx(ref["I_nomean"], rel=1e-12)


def test_constant_risk_local_moran_matches_the_asdar_code():
    ref = R["CR"]
    res = sp.moran_local(
        NC["cases"],
        _nc_w(),
        permutations=9999,
        seed=0,
        alternative="greater",
        population=NC["pop"],
    )
    np.testing.assert_allclose(res["u"], ref["z"], rtol=1e-12)
    np.testing.assert_allclose(res["Is"], ref["Ii"], rtol=1e-12, atol=1e-14)
    p = np.array(ref["p_greater"])
    se = np.sqrt(np.maximum(p * (1 - p), 1e-4) * (1 / 9999 + 1 / 19999))
    # 100 comparisons of two Monte Carlo p-values
    assert np.max(np.abs(res["p_sim"] - p) / se) < 4.5


# ------------------------------------------------------------ correlogram


@pytest.mark.parametrize("style, transform", [("W", "R"), ("B", "B"), ("C", "D")])
@pytest.mark.parametrize("rand", [True, False])
def test_geary_correlogram_matches_sp_correlogram(style, transform, rand):
    tab = sp.spatial_correlogram(
        COL["CRIME"],
        sp.W(dict(enumerate(COL["nb"]))),
        order=5,
        method="C",
        transform=transform,
        assumption="randomisation" if rand else "normality",
    )
    ref = np.array(R[f"corC_{style}_{str(rand).upper()}"])
    got = tab[["C", "expectation", "variance"]].to_numpy()
    np.testing.assert_allclose(got, ref, rtol=1e-10)


def test_geary_correlogram_with_neighbourless_units():
    """C equals R; R's variance mixes two unit counts (mechanism checked)."""
    v = np.sqrt(1000 * (np.array(NC["cases"]) + 1) / np.array(NC["pop"]))
    w = _nc_w()
    tab = sp.spatial_correlogram(v, w, order=5, method="C")
    ref = np.array(R["corC_nc"])
    np.testing.assert_allclose(tab["C"], ref[:, 0], rtol=1e-12)
    assert tab["n"].tolist() == [98] * 5
    z = v - v.mean()
    for k in range(1, 6):
        wk = w.lag_order(k)
        wk.transform = "R"
        S = wk.sparse.toarray()
        m, n = 98.0, 100.0  # units with neighbours, all units
        S0 = S.sum()
        S1 = 0.5 * np.sum((S + S.T) ** 2)
        S2 = np.sum((S.sum(0) + S.sum(1)) ** 2)
        kurt = m * np.sum(z**4) / np.sum(z**2) ** 2

        def variance(a, kk):
            # spdep::geary.test has `a` (the full count) in five places and
            # the adjusted count m in the others
            return (
                (m - 1) * S1 * (m**2 - 3 * a + 3 - (m - 1) * kk)
                - 0.25 * (m - 1) * S2 * (m**2 + 3 * a - 6 - (m**2 - a + 2) * kk)
                + S0**2 * (m**2 - 3 - (m - 1) ** 2 * kk)
            ) / (a * (m - 2) * (m - 3) * S0**2)

        assert variance(n, kurt) == pytest.approx(ref[k - 1, 2], rel=1e-10)
        assert variance(m, kurt * n / m) == pytest.approx(
            tab["variance"].iloc[k - 1], rel=1e-10
        )


def test_moran_correlogram_with_neighbourless_units():
    v = np.sqrt(1000 * (np.array(NC["cases"]) + 1) / np.array(NC["pop"]))
    tab = sp.spatial_correlogram(v, _nc_w(), order=5)
    got = tab[["I", "expectation", "variance"]].to_numpy()
    np.testing.assert_allclose(got, np.array(R["corI_nc"]), rtol=1e-10)


# ---------------------------------------------------- residual Moran tests


@pytest.mark.parametrize("style", ["W", "B"])
@pytest.mark.parametrize("model", [1, 2, 3])
@pytest.mark.parametrize("alternative", ["greater", "two.sided", "less"])
def test_residual_moran_three_methods(columbus, style, model, alternative):
    ref = R[f"moran_{style}_{model}_{alternative}"]
    X = np.ones((49, 1)) if model == 1 else columbus["X"]
    root = np.sqrt(columbus["df"]["HOVAL"]) if model == 3 else np.ones(49)
    root = np.asarray(root)
    y = np.asarray(columbus["df"]["CRIME"]) * root
    X = X * root[:, None]
    e = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    # R finds the saddlepoint with uniroot(tol = 1.5e-8) and integrates the
    # exact tail with integrate()'s default tolerance: about 1e-7 in z
    for method, key, tol in (
        ("normal", "normal", 1e-10),
        ("saddlepoint", "sad", 3e-7),
        ("exact", "exact", 3e-7),
    ):
        out = sp.moran_residuals(
            e,
            columbus["W"],
            row_normalize=style == "W",
            X=X,
            alternative=alternative,
            details=True,
            method=method,
        )
        assert out.value == pytest.approx(ref["I"], rel=1e-11)
        assert out.z_score == pytest.approx(ref[key], abs=tol)
        assert out.p_norm == pytest.approx(ref[key + "_p"], rel=1e-6)


@pytest.mark.parametrize("style", ["W", "B"])
@pytest.mark.parametrize("alternative", ["two.sided", "greater"])
def test_local_residual_moran(columbus, style, alternative):
    ref = R[f"local_{style}_{alternative}"]
    sad, exact = (np.array(ref[k], dtype=float) for k in ("sad", "exact"))
    kw = dict(X=columbus["X"], alternative=alternative, row_normalize=style == "W")
    a = sp.moran_local_residuals(
        columbus["e"], columbus["W"], method="saddlepoint", **kw
    )
    b = sp.moran_local_residuals(columbus["e"], columbus["W"], **kw)
    # for style B the R functions print I_i times 2 / n
    scale = 1.0 if style == "W" else 2.0 / 49
    np.testing.assert_allclose(a["I"] * scale, sad[:, 0], rtol=1e-10, atol=1e-13)
    np.testing.assert_allclose(a["expectation"] * scale, sad[:, 5], rtol=1e-9)
    np.testing.assert_allclose(a["variance"] * scale**2, sad[:, 6], rtol=1e-10)
    np.testing.assert_allclose(a["skewness"], sad[:, 7], rtol=1e-9)
    np.testing.assert_allclose(a["kurtosis"], sad[:, 8], rtol=1e-10)
    np.testing.assert_allclose(a["minimum"] * scale, sad[:, 9], rtol=1e-10)
    np.testing.assert_allclose(a["maximum"] * scale, sad[:, 10], rtol=1e-10)
    np.testing.assert_allclose(a["z"], sad[:, 3], atol=3e-7)
    np.testing.assert_allclose(a["p_value"], sad[:, 4], atol=1e-7)
    np.testing.assert_allclose(b["z"], exact[:, 3], atol=3e-7)
    np.testing.assert_allclose(b["p_value"], exact[:, 4], atol=1e-7)


# ------------------------------------------------- APLE, spautolm, bptest


def test_aple(columbus):
    for style in ("W", "B"):
        got = sp.aple(columbus["e"], columbus["W"], row_normalize=style == "W")
        # the trace and the eigenvalue form of the second term coincide
        for trace in ("TRUE", "FALSE"):
            assert got == pytest.approx(R[f"aple_{style}_{trace}"], rel=1e-12)
    y = columbus["df"]["CRIME"]
    assert sp.aple(y - y.mean(), columbus["W"]) == pytest.approx(
        R["aple_crime"], rel=1e-12
    )


@pytest.mark.parametrize(
    "family, style, weighted",
    [
        (f, s, w)
        for f in ("SAR", "SMA", "CAR")
        for s in ("B", "W")
        for w in (False, True)
        if not (f == "CAR" and (s == "W" or w))
    ],
)
def test_spautolm(columbus, family, style, weighted):
    ref = R[f"spautolm_{family}_{style}_{str(weighted).upper()}"]
    args = (columbus["W"], columbus["df"], FORMULA)
    kw = dict(
        family=family, weights="w" if weighted else None, row_normalize=style == "W"
    )
    res = sp.spautolm(*args, **kw)
    # R's optimize() leaves lambda about 1e-8 from the maximum
    np.testing.assert_allclose(res.params.iloc[:3], ref["coef"], rtol=1e-7)
    assert res.params["lambda"] == pytest.approx(ref["lambda"], rel=1e-6)
    np.testing.assert_allclose(res.std_errors.iloc[:3], ref["se"], rtol=1e-7)
    assert res.diagnostics["sigma2"] == pytest.approx(ref["s2"], rel=1e-7)
    assert res.diagnostics["Log-Likelihood"] == pytest.approx(ref["LL"], abs=1e-9)
    assert res.diagnostics["LR"] == pytest.approx(ref["LR"], abs=1e-9)
    np.testing.assert_allclose(res.model_info["interval"], ref["interval"], rtol=1e-9)
    # R differentiates the likelihood numerically with forward steps; the
    # extrapolated curvature gives ours (test_ts_spatial_tight_parity.py)
    assert res.std_errors["lambda"] == pytest.approx(ref["lambda_se"], rel=4e-4)
    adj = sp.spautolm(*args, adj_se=True, **kw)
    np.testing.assert_allclose(adj.std_errors.iloc[:3], ref["se_adj"], rtol=1e-7)
    if family != "SMA":  # R uses lambda W u for the moving average too
        np.testing.assert_allclose(
            res.data_info["fitted_values"], ref["fitted"], rtol=1e-6
        )
        np.testing.assert_allclose(
            res.data_info["signal"], ref["stoch"], rtol=1e-6, atol=1e-7
        )


def test_weighted_car_equals_spautolm_with_the_transposed_weights(columbus):
    """weights_i w_ij symmetric: the conditional model is well defined."""
    res = sp.spautolm(
        columbus["W"],
        columbus["df"],
        FORMULA,
        family="CAR",
        weights="nn",
        row_normalize=True,
    )
    ref = R["car_transposed"]
    assert res.model_info["car_neighbours"] == "as given"
    np.testing.assert_allclose(res.params.iloc[:3], ref["coef"], rtol=1e-7)
    np.testing.assert_allclose(res.std_errors.iloc[:3], ref["se"], rtol=1e-7)
    assert res.params["lambda"] == pytest.approx(ref["lambda"], rel=1e-7)
    assert res.diagnostics["Log-Likelihood"] == pytest.approx(ref["LL"], abs=1e-9)


def test_weighted_car_with_asymmetric_precision_in_R(columbus):
    """What spautolm computes for a symmetric W and unequal weights.

    With ``P = T (I - lambda W)`` (not symmetric) R's coefficients are
    ``(X'P X)^-1 X'P' y`` and its variance ``e'P e / n``: the normal equations
    of no likelihood. Both precision matrices that are symmetric give a
    higher likelihood than R's fit.
    """
    ref = R["spautolm_CAR_B_TRUE"]
    X, y = columbus["X"], np.asarray(columbus["df"]["CRIME"])
    t = np.asarray(columbus["df"]["w"])
    P = t[:, None] * (np.eye(49) - ref["lambda"] * columbus["W"])
    b = np.linalg.solve(X.T @ P @ X, X.T @ P.T @ y)
    np.testing.assert_allclose(b, ref["coef"], rtol=1e-10)
    e = y - X @ b
    assert float(e @ P @ e) / 49 == pytest.approx(ref["s2"], rel=1e-10)
    res = sp.spautolm(columbus["W"], columbus["df"], FORMULA, family="CAR", weights="w")
    assert res.model_info["car_neighbours"].startswith("w_ij * sqrt")
    assert res.diagnostics["Log-Likelihood"] > ref["LL"] + 1.0
    assert res.diagnostics["Log-Likelihood (lambda = 0)"] == pytest.approx(
        ref["LL0"], abs=1e-9
    )


@pytest.mark.parametrize(
    "key, fit",
    [
        ("lag", "sar"),
        ("error", "sem"),
        ("sdm", "sdm"),
        ("sdem", "sdem"),
        ("sac", "sac"),
    ],
)
def test_breusch_pagan_after_spatial_models(columbus, key, fit):
    res = getattr(sp, fit)(columbus["W"], columbus["df"], FORMULA)
    ref = R[f"bp_{key}"]
    for name, kw in (
        ("stud", {}),
        ("raw", {"studentize": False}),
        ("inc", {"variables": "INC"}),
    ):
        out = sp.spatial_hettest(res, **kw)
        # residuals at two optimisers' estimates
        assert out["statistic"] == pytest.approx(ref[name]["stat"], rel=3e-7)
        assert out["df"] == ref[name]["df"]
        assert out["p_value"] == pytest.approx(ref[name]["p"], rel=2e-6)
