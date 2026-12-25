"""Options of the spatial functions against R and Stata.

References: ``_fixtures/option_values_spatial_R.json`` (spdep, spatialreg,
GWmodel, fixest, splm; ``_generate_option_values_spatial_R.R``) and
``_fixtures/option_values_spatial_Stata.csv`` (``spregress, ml``;
``_generate_option_values_spatial_Stata.do``). The data are the files of
older spatial fixtures, named in the R script.

Notes on what is compared
-------------------------
* ``sp.spatial_did(event_study=True)`` is the two-way fixed-effects
  regression on event-time dummies and their spatial lags; the reference is
  ``fixest::feols`` on the same columns, with the small-sample factor that
  counts the slopes only (``ssc(K.fixef = "none")``), as in the older test of
  the static model.
* ``GWmodel::gwr.multiscale`` centres nothing here and iterates to 1e-13, so
  both programs are at the fixed point of the same back-fitting map.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FX = Path(__file__).parent / "_fixtures"


def _json(name):
    return json.loads((FX / name).read_text(encoding="utf-8"))


R = _json("option_values_spatial_R.json")
SRC = _json("spatial_rates_esda_R.json")
STATA = pd.read_csv(
    FX / "option_values_spatial_Stata.csv",
    float_precision="round_trip",
    na_values=".",
)
TIGHT = 1e-10
ALT = {"less": "less", "greater": "greater", "two.sided": "two-sided"}


@pytest.fixture(scope="module")
def columbus():
    df = pd.DataFrame({k: SRC["columbus"][k] for k in ("CRIME", "INC", "HOVAL")})
    A = np.zeros((49, 49))
    for i, nb in enumerate(SRC["columbus"]["nb"]):
        A[i, nb] = 1.0
    X = np.column_stack([np.ones(49), df["INC"], df["HOVAL"]])
    e = df["CRIME"] - X @ np.linalg.lstsq(X, df["CRIME"], rcond=None)[0]
    return df, A, X, np.asarray(e)


def _w(nb, style):
    w = sp.W(dict(enumerate(nb)))
    w.transform = {"W": "R", "B": "B"}[style]
    return w


# ------------------------------------------------------------------- Moran
@pytest.mark.parametrize("style", ["W", "B"])
@pytest.mark.parametrize("randomisation", [True, False])
def test_moran_upper_tail(columbus, style, randomisation):
    ref = R[f"moran_{style}_{str(randomisation).upper()}"]
    r = sp.moran(
        columbus[0]["CRIME"],
        _w(SRC["columbus"]["nb"], style),
        permutations=0,
        two_tailed=False,
        assumption="randomisation" if randomisation else "normality",
    )
    got = [r.value, r.expectation, r.variance, r.z_score, r.p_norm]
    np.testing.assert_allclose(got, ref, rtol=TIGHT)


@pytest.mark.parametrize("style", ["W", "B"])
@pytest.mark.parametrize("alternative", list(ALT))
def test_local_moran_alternatives(columbus, style, alternative):
    ref = np.array(R[f"localmoran_{style}_{alternative}"], dtype=float)
    r = sp.moran_local(
        columbus[0]["CRIME"],
        _w(SRC["columbus"]["nb"], style),
        permutations=9,
        seed=0,
        alternative=ALT[alternative],
    )
    np.testing.assert_allclose(r["Is"], ref[:, 0], rtol=TIGHT)
    np.testing.assert_allclose(r["Z_Is"], ref[:, 3], rtol=1e-9)
    np.testing.assert_allclose(r["p_norm"], ref[:, 4], rtol=1e-8)


@pytest.mark.parametrize("style", ["W", "B"])
@pytest.mark.parametrize("alternative", list(ALT))
def test_local_residual_moran_alternatives(columbus, style, alternative):
    _, A, X, e = columbus
    ref = R[f"resid_local_{style}_{alternative}"]
    sad = np.array(ref["sad"], dtype=float)
    exact = np.array(ref["exact"], dtype=float)
    kw = dict(X=X, alternative=ALT[alternative], row_normalize=style == "W")
    normal = sp.moran_local_residuals(e, A, method="normal", **kw)
    # localmoran.sad prints the normal deviate and its p-value in columns 2, 3.
    # Its two-sided value is 2 (1 - Phi(z)) without the absolute value, hence
    # above one for every negative z; ours is twice the smaller tail.
    p_r = sad[:, 2]
    if alternative == "two.sided":
        assert np.all((p_r > 1) == (sad[:, 1] < 0)) and p_r.max() > 1.9
        p_r = np.where(p_r > 1, 2 - p_r, p_r)
    np.testing.assert_allclose(normal["z"], sad[:, 1], rtol=1e-9)
    np.testing.assert_allclose(normal["p_value"], p_r, rtol=1e-8)
    for method, tab in (("saddlepoint", sad), ("exact", exact)):
        got = sp.moran_local_residuals(e, A, method=method, **kw)
        # uniroot(tol = 1.5e-8) and integrate()'s default tolerance in R
        np.testing.assert_allclose(got["z"], tab[:, 3], atol=3e-7)
        np.testing.assert_allclose(got["p_value"], tab[:, 4], atol=1e-7)


@pytest.mark.parametrize("style", ["W", "B"])
@pytest.mark.parametrize("alternative", list(ALT))
def test_eb_moran_alternatives(style, alternative):
    nc = SRC["nc"]
    r = sp.eb_moran(
        nc["cases"],
        nc["pop"],
        _w(nc["nb"], style),
        permutations=0,
        alternative=ALT[alternative],
    )
    got = [r.value, r.expectation, r.variance, r.z_score, r.p_norm]
    np.testing.assert_allclose(got, R[f"ebmoran_{style}_{alternative}"], rtol=TIGHT)


def test_eb_moran_simulated_tails():
    """The two one-sided p-values count complementary sets of the same draws,
    and the two-sided one counts distances from the mean of the draws."""
    nc = SRC["nc"]
    w = _w(nc["nb"], "W")
    fits = {
        a: sp.eb_moran(
            nc["cases"], nc["pop"], w, permutations=499, seed=3, alternative=a
        )
        for a in ("less", "greater", "two-sided")
    }
    r = fits["less"]
    s = r.simulations
    assert fits["less"].p_sim == (1 + np.sum(s <= r.value)) / 500
    assert fits["greater"].p_sim == (1 + np.sum(s >= r.value)) / 500
    far = np.abs(s - s.mean()) >= abs(r.value - s.mean())
    assert fits["two-sided"].p_sim == (1 + far.sum()) / 500


@pytest.mark.parametrize("style", ["W", "B"])
def test_lm_tests_with_and_without_row_normalisation(columbus, style):
    df, A, _, _ = columbus
    got = sp.lm_tests("CRIME ~ INC + HOVAL", df, A, row_normalize=style == "W")
    ref = R[f"rstests_{style}"]
    names = {
        "LM_err": "RSerr",
        "LM_lag": "RSlag",
        "Robust_LM_err": "adjRSerr",
        "Robust_LM_lag": "adjRSlag",
        "SARMA": "SARMA",
    }
    assert set(got) == set(names)
    for ours, theirs in names.items():
        np.testing.assert_allclose(got[ours], ref[theirs], rtol=1e-9, err_msg=ours)


# ---------------------------------------------------------- maximum likelihood
@pytest.mark.parametrize("model", ["sdem", "gns"])
@pytest.mark.parametrize("sample", [1, 2])
def test_durbin_error_models_with_raw_weights(model, sample):
    df = pd.read_csv(
        FX / f"spatial_durbin_error_{sample}.csv", float_precision="round_trip"
    )
    A = df[[f"w{j + 1}" for j in range(len(df))]].to_numpy() / 10
    r = getattr(sp, model)(A, df, "y ~ x1 + x2", row_normalize=False)
    ref = STATA[STATA["case"] == f"{sample}_{model}"].set_index("term")
    assert r.model_info["loglik"] == pytest.approx(ref.loc["ll", "b"], rel=1e-11)
    names = {
        "const": "y:_cons",
        "x1": "y:x1",
        "x2": "y:x2",
        "W_x1": "W:x1",
        "W_x2": "W:x2",
        "rho": "W:y",
        "lambda": "W:e.y",
    }
    for ours, theirs in names.items():
        if theirs == "W:y" and model == "sdem":
            continue
        b, se = ref.loc[theirs, ["b", "se"]]
        assert r.params[ours] == pytest.approx(b, rel=1e-6), ours
        assert r.std_errors[ours] == pytest.approx(se, rel=1e-6), ours


# ------------------------------------------------- GWR without a constant
@pytest.fixture(scope="module")
def georgia():
    d = pd.read_csv(FX / "spatial_survey_georgia.csv", float_precision="round_trip")
    return (
        d[["X", "Y"]].to_numpy(float),
        d["PctBach"].to_numpy(float),
        d[["PctRural", "PctPov", "PctBlack"]].to_numpy(float),
    )


def test_gwr_without_a_constant(georgia):
    xy, y, X = georgia
    r = sp.gwr(xy, y, X, bw=50, add_constant=False)
    ref = R["gwr0"]
    np.testing.assert_allclose(r.params, ref["betas"], rtol=1e-8)
    np.testing.assert_allclose(r.se, ref["se"], rtol=1e-8)
    assert r.aicc == pytest.approx(ref["diag"]["AICc"], rel=TIGHT)


@pytest.mark.parametrize("criterion", ["AICc", "CV"])
@pytest.mark.parametrize("kernel", ["bisquare", "gaussian"])
def test_gwr_bandwidth_without_a_constant(georgia, criterion, kernel):
    xy, y, X = georgia
    bw = sp.gwr_bandwidth(
        xy, y, X, kernel=kernel, criterion=criterion, add_constant=False
    )
    assert bw == R[f"bw0_{criterion}_{kernel}"]


def _mgwr(georgia, **kw):
    xy, y, X = georgia
    return sp.mgwr(
        xy, y, X, add_constant=False, tol=1e-13, max_iter=50000, kernel_eps=1.0, **kw
    )


@pytest.mark.parametrize("rss_score", [False, True])
@pytest.mark.parametrize("kernel", ["bisquare", "gaussian", "gaussian_unscaled"])
def test_mgwr_without_a_constant(georgia, kernel, rss_score):
    ref = R["mgwr0_bisquare" if kernel == "bisquare" else "mgwr0_gaussian"]
    bws = np.array(ref["bws"], dtype=float)
    if kernel == "gaussian_unscaled":  # exp(-u^2) = exp(-(sqrt(2) u)^2 / 2)
        bws = bws * np.sqrt(2)
    r = _mgwr(
        georgia, kernel=kernel, fixed=kernel != "bisquare", bws=bws, rss_score=rss_score
    )
    assert r.converged
    # a relative change of 1e-13 in the RSS stops earlier than the same change
    # in the fitted values: the RSS is flat to first order at the fixed point
    rtol = 1e-6 if rss_score else 1e-8
    np.testing.assert_allclose(r.params, ref["betas"], rtol=rtol, atol=rtol)
    np.testing.assert_allclose(r.predicted, ref["yhat"], rtol=rtol)


# ------------------------------------------------------------- spatial_did
@pytest.fixture(scope="module")
def did():
    df = pd.read_csv(FX / "dec20_spatial_did.csv", float_precision="round_trip")
    W = pd.read_csv(FX / "dec20_spatial_did_W.csv", float_precision="round_trip")
    return df, W.to_numpy(float)


_DID = dict(y="y", treat="d", unit="unit", time="time")


@pytest.mark.parametrize("se_type", ["cluster", "robust"])
def test_spatial_did_with_raw_weights(did, se_type):
    df, W = did
    ref = R[f"did_raw_{se_type}"]
    r = sp.spatial_did(df, W=W, se_type=se_type, normalize_W=False, **_DID)
    tab = r.coefficients.set_index("variable")
    for ours, theirs in {"d": "d", "W_d": "wd"}.items():
        assert tab.loc[ours, "coef"] == pytest.approx(ref["coef"][theirs], rel=TIGHT)
        assert tab.loc[ours, "se"] == pytest.approx(ref["se"][theirs], rel=TIGHT)


def test_spatial_did_unit_order(did):
    """Permuting W together with ``unit_order`` changes nothing."""
    df, W = did
    units = np.sort(df["unit"].unique())
    perm = np.random.default_rng(1).permutation(len(units))
    a = sp.spatial_did(df, W=W, **_DID)
    b = sp.spatial_did(df, W=W[np.ix_(perm, perm)], unit_order=units[perm], **_DID)
    np.testing.assert_allclose(
        b.coefficients[["coef", "se"]], a.coefficients[["coef", "se"]], rtol=TIGHT
    )


@pytest.mark.parametrize(
    "case, base, normalize",
    [("base1_W", -1, True), ("base2_W", -2, True), ("base2_raw", -2, False)],
)
def test_spatial_did_event_study(did, case, base, normalize):
    df, W = did
    r = sp.spatial_did(
        df,
        W=W,
        event_study=True,
        event_window=(-2, 2),
        event_base=base,
        normalize_W=normalize,
        **_DID,
    )
    ref = R[f"did_es_{case}"]
    es = r.detail["event_study"]
    assert len(es) == 8 and base not in set(es["relative_time"])
    for _, row in es.iterrows():
        nm = f"E{row['relative_time']}".replace("-", "m")
        nm = nm if row["effect"] == "direct" else "S" + nm
        assert row["estimate"] == pytest.approx(ref["coef"][nm], rel=1e-9), nm
        assert row["se"] == pytest.approx(ref["se"][nm], rel=1e-9), nm
        # both take t with G - 1 degrees of freedom
        assert row["pvalue"] == pytest.approx(ref["p"][nm], rel=1e-8), nm
    pre = r.detail["pretrend_test"]
    got = [pre["direct"]["statistic"], pre["spillover"]["statistic"]]
    np.testing.assert_allclose(got, ref["wald"], rtol=1e-8)


# ----------------------------------------------------------- weights files
def test_read_gal_in_a_given_order():
    ref = R["gal_order"]
    w = sp.read_gal(FX / "dec20_spatial_lat.gal", id_order=ref["ids"])
    want = np.zeros((30, 30))
    for i, nb in enumerate(ref["neighbours"]):
        want[i, np.asarray(nb) - 1] = 1.0
    np.testing.assert_array_equal(w.full(), want)


def test_read_gwt_in_a_given_order():
    """The rows and columns follow ``id_order``; the default order is compared
    with ``read.gwt2nb`` in test_dec20_spatial_R_parity.py."""
    path = FX / "dec20_spatial_knn.gwt"
    base = sp.read_gwt(path).full()
    n = len(base)
    perm = np.random.default_rng(2).permutation(n)
    w = sp.read_gwt(path, id_order=[int(i) + 1 for i in perm])
    np.testing.assert_array_equal(w.full(), base[np.ix_(perm, perm)])


# --------------------------------------------------- spatial_panel(W_error=)
@pytest.mark.parametrize("errors", ["sem", "semre", "semsr"])
def test_spatial_panel_error_weights(errors):
    d = pd.read_csv(FX / "spatial_panel_serial.csv", float_precision="round_trip")
    A = np.zeros((30, 30))
    for i in range(5):
        for j in range(6):
            k = i * 6 + j
            if j < 5:
                A[k, k + 1] = A[k + 1, k] = 1.0
            if i < 4:
                A[k, k + 6] = A[k + 6, k] = 1.0
    W = A / A.sum(1, keepdims=True)
    W2 = ((W @ W) > 0).astype(float)
    np.fill_diagonal(W2, 0.0)
    W2 = W2 / W2.sum(1, keepdims=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.spatial_panel(
            d,
            "y ~ x1 + x2",
            entity="id",
            time="year",
            W=W,
            W_error=W2,
            model="sac",
            effects="re" if errors == "semre" else "pooled",
            serial="ar1" if errors == "semsr" else None,
            vce="gls",
        )
    ref = R[f"w2_{errors}"]
    # nlminb leaves splm up to 1e-8 below the maximum of the log-likelihood,
    # so about 1e-6 away from it in the parameters
    assert r.log_likelihood == pytest.approx(ref["ll"], abs=1e-8)
    assert r.log_likelihood >= ref["ll"] - 1e-10
    np.testing.assert_allclose(r.params.iloc[:3], ref["b"], atol=3e-6)
    assert r.params["lambda"] == pytest.approx(
        ref["err"]["rho2" if "rho2" in ref["err"] else "rho"], abs=5e-6
    )
    assert r.params["rho"] == pytest.approx(ref["ar"], abs=5e-6)
