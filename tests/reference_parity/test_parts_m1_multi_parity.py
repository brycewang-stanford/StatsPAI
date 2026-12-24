"""Remaining options of twelve estimators against R and Stata.

References: ``_fixtures/_generate_parts_m1_multi.R`` (np, panelvar, WeightIt,
sirt, causal.decomp, rdpower, base R) and ``_generate_parts_m1_multi.do``
(factor / predict, pc_dd_analytic).
"""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
BW = [0.8, 0.9]


@pytest.fixture(scope="module")
def ref():
    text = (FIX / "parts_m1_multi_R.json").read_text(encoding="utf-8")
    return json.loads(text)


def _csv(name: str) -> pd.DataFrame:
    return pd.read_csv(FIX / name, float_precision="round_trip")


@pytest.fixture(scope="module")
def semi():
    return _csv("np_semi_data.csv")


# ----------------------------------------------------- nonparametric tests


@pytest.mark.parametrize("degree, kind", [(0, "lc"), (1, "ll")])
def test_npsig_studentised_statistic(semi, ref, degree, kind) -> None:
    """The default divides each squared gradient by its sandwich variance,
    built in R from the weights of ``np::npreg``. ``npsigtest`` divides by
    the squared ``gerr`` of ``npreg``; the gradients are the same."""
    r = ref["npsig"][kind]
    np.testing.assert_allclose(r["np_in"], r["np_from_gerr"], rtol=1e-12)
    for j, v in enumerate(["a", "w"]):
        fit = sp.npsig_test(
            semi, "y", ["a", "w"], v, degree=degree, bandwidth=BW, n_boot=1
        )
        assert fit.statistic == pytest.approx(r["sandwich"][j], rel=1e-9)
        assert fit.raw == pytest.approx(r["unstudentised"][j], rel=1e-9)


def test_nphet_with_the_nonparametric_mean(semi, ref) -> None:
    fit = sp.nphet_test(semi, "y", ["a", "w"], bandwidth=BW, n_boot=0)
    r = ref["nphet"]
    assert fit.details["sigma2"] == pytest.approx(r["sigma2"], rel=1e-10)
    assert fit.raw == pytest.approx(r["raw"], rel=1e-8)
    assert fit.statistic == pytest.approx(r["statistic"], rel=1e-8)


def test_klein_spady_variance_of_np_moves_with_the_location_of_x(semi, ref) -> None:
    """np's variance leaves out the projection of the regressors on the
    index: it is the inverse of ``sum g'^2 x x' / (G (1 - G))``, which changes
    when 10 is added to a regressor although the model does not. Ours has
    ``x - E[x | index]``, the efficient information, and does not move."""
    from statspai.nonparametric.single_index import _Index, _index_covariance

    y = semi["k"].to_numpy(dtype=float)
    ours = []
    for key, shift in (("data", 0.0), ("shifted", 10.0)):
        X = semi[["a", "b", "w"]].to_numpy(dtype=float) + [0.0, shift, 0.0]
        engine = _Index(y, X, "gaussian", True)
        v = engine.index(np.array([0.8, -0.5]))
        G, slope, W = engine.fit_at(v, v, 0.5, y)
        np.testing.assert_allclose(G, ref["ks"][key]["fitted"], rtol=1e-9)
        R = slope[:, None] * X[:, 1:]
        raw = np.linalg.inv((R / (G * (1 - G))[:, None]).T @ R)
        np.testing.assert_allclose(ref["ks"][key]["vcov"], raw, rtol=1e-7)
        ours.append(
            _index_covariance(X[:, 1:], slope, W, G, y - G, True, "nonrobust", None)
        )
    np.testing.assert_allclose(ours[0], ours[1], rtol=1e-8)
    theirs = [np.array(ref["ks"][k]["vcov"]) for k in ("data", "shifted")]
    assert theirs[1][0, 0] / theirs[0][0, 0] < 0.5


# --------------------------------------------------------------- panel VAR


def _responses(fit, kind: str) -> dict:
    table = fit.irf(5, kind=kind)
    return {
        shock: g.pivot(index="horizon", columns="response", values="irf").to_numpy()
        for shock, g in table.groupby("impulse")
    }


@pytest.mark.parametrize(
    "key, options, scale",
    [
        ("fod1", {"lags": 1, "transformation": "fod", "steps": "twostep"}, 1.0),
        ("fod2", {"lags": 2, "transformation": "fod", "steps": "onestep"}, 1.0),
        # panelvar takes the variance of a difference of two innovations for
        # that of one
        ("fd1", {"lags": 1, "transformation": "fd", "steps": "twostep"}, 2**0.5),
    ],
)
def test_panel_var_impulse_responses(ref, key, options, scale) -> None:
    panel = _csv("dec20_ts2_panel.csv")
    fit = sp.panel_var(panel, ["y1", "y2"], "id", "year", **options)
    r = ref["pvar"][key]
    np.testing.assert_allclose(
        fit.stability()["modulus"], np.atleast_1d(r["modulus"]), rtol=1e-8
    )
    for kind, name in (("orthogonal", "oirf"), ("generalized", "girf")):
        ours = _responses(fit, kind)
        for shock in ("y1", "y2"):
            np.testing.assert_allclose(
                scale * ours[shock], r[name][shock], rtol=1e-7, atol=1e-11
            )


def test_panel_var_fixed_effects_responses(ref) -> None:
    """``pvarfeols`` has the same within coefficients, but its residuals keep a
    mean within each unit (up to 0.6), so its innovation covariance is not
    that of the within regression. Taking those means out gives ours."""
    panel = _csv("dec20_ts2_panel.csv")
    fit = sp.panel_var(panel, ["y1", "y2"], "id", "year", lags=1, method="fe")
    r = ref["pvar"]["fe"]
    A = fit.lag_matrices()[0]
    np.testing.assert_allclose(A, r["coef"], rtol=1e-9)
    assert r["largest_unit_mean"] > 0.1
    dof = fit.n_obs - fit.n_groups - 2
    np.testing.assert_allclose(
        fit.sigma_u, np.array(r["ssr_demeaned"]) / dof, rtol=1e-9
    )
    # its responses are A^h times the factor of its own covariance
    theirs = np.array([r["oirf"]["y1"], r["oirf"]["y2"]])
    factor = np.linalg.cholesky(np.array(r["ssr"]) / (r["n"] - 2))
    ours = _responses(fit, "orthogonal")
    own = np.linalg.cholesky(fit.sigma_u.to_numpy())
    for h in range(6):
        power = np.linalg.matrix_power(A, h)
        np.testing.assert_allclose(theirs[:, h].T, power @ factor, atol=1e-10)
        both = np.column_stack([ours["y1"][h], ours["y2"][h]])
        np.testing.assert_allclose(both, power @ own, atol=1e-12)


def test_panel_var_unit_shock_is_the_power_of_the_lag_matrix() -> None:
    panel = _csv("dec20_ts2_panel.csv")
    fit = sp.panel_var(panel, ["y1", "y2"], "id", "year", lags=1)
    A = fit.lag_matrices()[0]
    ours = _responses(fit, "unit")
    np.testing.assert_allclose(ours["y2"][3], np.linalg.matrix_power(A, 3)[:, 1])
    with pytest.raises(sp.exceptions.MethodIncompatibility):
        fit.irf(3, kind="cholesky")
    with pytest.raises(sp.exceptions.MethodIncompatibility):
        fit.irf(-1)


# ------------------------------------------------------------ factor scores


@pytest.mark.parametrize("method", ["pf", "ml"])
@pytest.mark.parametrize("rotation", ["none", "varimax", "promax"])
def test_factor_scores_match_stata_predict(method, rotation) -> None:
    data = _csv("pc_regression_factor.csv")
    want = _csv("parts_m1_scores_Stata.csv")
    fit = sp.factor(data, list("abcdef"), method=method, n_factors=2)
    if rotation != "none":
        fit = fit.rotate(rotation)
    # two optimisers of the maximum likelihood fit; pf is closed form
    atol = 1e-7 if method == "ml" else 1e-9
    for letter, kind in (("r", "regression"), ("b", "bartlett")):
        ours = fit.scores(method=kind).to_numpy()[:40]
        ref = want[[f"{method}_{rotation}_{letter}{j}" for j in (1, 2)]].to_numpy()
        # the sign and the order of factors are conventions
        corr = np.corrcoef(ours.T, ref.T)[:2, 2:]
        order = np.abs(corr).argmax(axis=1)
        assert sorted(order) == [0, 1]
        sign = np.sign(corr[[0, 1], order])
        ref = ref[:, order] * sign
        np.testing.assert_allclose(
            ours, ref[:, order] * sign, rtol=0, atol=atol, err_msg=kind
        )
    if rotation == "varimax":
        # the search used to stop on the criterion, 6e-7 from its maximum
        left = _angle_to_the_varimax_maximum(fit.loadings.to_numpy())
        assert abs(left) < 1e-10


def _angle_to_the_varimax_maximum(L: np.ndarray) -> float:
    """Kaiser's closed form for two factors."""
    u, v = L[:, 0] ** 2 - L[:, 1] ** 2, 2 * L[:, 0] * L[:, 1]
    p = len(L)
    num = 2 * (u @ v - u.sum() * v.sum() / p)
    den = u @ u - v @ v - (u.sum() ** 2 - v.sum() ** 2) / p
    return float(np.arctan2(num, den) / 4)


def test_bartlett_scores_reproduce_the_factors_without_noise() -> None:
    data = _csv("pc_regression_factor.csv")
    fit = sp.factor(data, list("abcdef"), method="ml", n_factors=2)
    f = np.array([[1.0, -0.5], [0.2, 2.0]])
    x = f @ fit.loadings.to_numpy().T
    rows = pd.DataFrame(
        x * data.std().to_numpy() + data.mean().to_numpy(), columns=list("abcdef")
    )
    np.testing.assert_allclose(fit.scores(rows, method="bartlett"), f, atol=1e-10)
    with pytest.raises(sp.exceptions.MethodIncompatibility):
        fit.scores(method="thomson")


# ------------------------------------------- external validity, Dirichlet, AKM


def test_pate_calibration_and_aipw(ref) -> None:
    trial, target = _csv("inference_dec20.csv"), _csv("inference_dec20_target.csv")
    for method in ("calibration", "aipw"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = sp.pate(
                trial, target, y="y", treatment="d", covariates=["x", "w"],
                method=method, n_boot=2, seed=0,
            )  # fmt: skip
        assert fit.estimate == pytest.approx(ref["pate"][method], rel=1e-9), method


def test_dirichlet_of_a_concentrated_sample(ref) -> None:
    """Precision above 4,000: sirt's fixed point stops with a score of 2e-5,
    8.6e-5 from the root of the score equations; ours is that root."""
    r = ref["dirichlet"]
    data = _csv("parts_m1_dirichlet.csv")
    fit = sp.dirichlet_mle(data)
    np.testing.assert_allclose(fit.alpha, r["alpha"], rtol=1e-8)
    assert r["score"] < 1e-13 < 1e-6 < r["score_sirt"]
    gap = np.abs(np.array(r["sirt"]) / r["alpha"] - 1).max()
    assert 5e-5 < gap < 1e-4


def test_dirichlet_fallback_step_reaches_the_same_maximum(ref) -> None:
    from statspai.mcmc import dirichlet as module

    x = _csv("parts_m1_dirichlet.csv").to_numpy()
    s = np.log(x / x.sum(axis=1, keepdims=True)).mean(axis=0)
    a = np.array(ref["dirichlet"]["alpha"])
    # Minka's fixed point a = psi^-1(psi(A) + s) has the maximum as its root
    step = module._inv_digamma(module.special.digamma(a.sum()) + s)
    np.testing.assert_allclose(step, a, rtol=1e-9)


def test_akm_with_time_effects_and_the_homoskedastic_correction(ref) -> None:
    data = _csv("parts_m1_akm.csv")
    fit = sp.akm(
        data, "y", "worker", "firm", time="year", covariates=["x"], leverage="exact"
    )
    r = ref["akm"]
    assert fit.nobs == len(data)
    np.testing.assert_allclose(fit.params, r["beta"], rtol=1e-10)
    np.testing.assert_allclose(fit.std_errors, r["se"], rtol=1e-10)
    rows = ["var_alpha", "var_psi", "cov"]
    table = fit.decomposition
    assert table.loc["var_y", "plugin"] == pytest.approx(r["var_y"], rel=1e-10)
    np.testing.assert_allclose(table.loc[rows, "plugin"], r["plugin"], rtol=1e-9)
    np.testing.assert_allclose(
        table.loc[rows, "homoskedastic"], r["homoskedastic"], rtol=1e-9
    )
    assert table.loc["var_resid", "homoskedastic"] == pytest.approx(r["sigma2"])
    np.testing.assert_allclose(table.loc[rows, "kss"], r["kss_demeaned"], rtol=1e-9)


# ---------------------------------------------- disparity, power, summaries


def test_disparity_with_a_binary_mediator_in_linear_models(ref) -> None:
    d = _csv("dec22_disparity.csv")
    d["m"] = (d.m > d.m.median()).astype(float)
    fit = sp.disparity_decompose(
        d, y="y", group="g", mediator="m", covariates=["c1", "c2"]
    )
    ours = [fit.total_disparity, fit.disparity_remaining, fit.disparity_reduction]
    np.testing.assert_allclose(ours, ref["disparity"], rtol=1e-9)


def test_power_rd_at_the_biased_effect_is_rdpower_conventional_power(ref) -> None:
    """rdpower's ``bias()`` shifts the effect by ``B_l h_l^2 + B_r h_r^2`` in
    its conventional power; that sum is ``effect_size`` here."""
    for r in ref["rdpower"]:
        h = r["h"]
        effect = r["tau"] + r["bias"][0] * h[0] ** 2 + r["bias"][1] * h[1] ** 2
        # sigma such that sigma sqrt(2 C_K / (n h f)) is rdpower's error
        sigma = r["se"] / np.sqrt(2 * 4.8 / 500)
        ours = sp.power_rd(1000, effect, bandwidth=0.5, sigma=sigma)
        assert float(ours.power) == pytest.approx(r["power"], rel=1e-9)


def test_power_did_is_pc_dd_analytic_at_the_average_correlations() -> None:
    """The averages of the AR(1) matrix over its pre, post and cross blocks,
    passed to ``avgcor()``, give the power of ``rho=``."""
    text = (FIX / "parts_m1_pcpanel_Stata.txt").read_text(encoding="utf-8")
    rows = re.findall(r"^ +(\d+(?: +-?[\d.]+){6})\s*$", text, flags=re.M)
    rhos = [0.5, 0.8, 0.6, 0.9, -0.4]
    assert len(rows) == len(rhos)
    for row, rho in zip(rows, rhos):
        n, mde, power, p, pre, post, var = map(float, row.split())
        ours = sp.power_did(
            n=n, effect_size=mde, n_periods=int(pre + post),
            n_treated_periods=int(post), rho=rho, sigma=var**0.5, prop_treat=p,
            test="t",
        )  # fmt: skip
        assert float(ours.power) == pytest.approx(power, abs=5.1e-5)


def test_summaries_of_a_specification_curve(ref) -> None:
    d = _csv("parts_m1_misc.csv")
    r = ref["curve"]
    out = sp.spec_curve(
        d, y="y", x="x1", controls=[[], ["x2"], ["xneg"], ["x2", "xneg"]],
        se_types=["nonrobust"],
    )  # fmt: skip
    ours = np.sort(out.results_df["estimate"].to_numpy())
    np.testing.assert_allclose(ours, np.sort(r["estimate"]), rtol=1e-10)
    assert out.median_estimate == pytest.approx(r["median"], rel=1e-10)
    assert out.share_significant == r["share_significant"]
    assert out.share_positive == r["share_positive"]


def test_stability_summary_of_a_robustness_report(ref) -> None:
    d = _csv("parts_m1_misc.csv")
    r = ref["curve"]
    base, other = r["estimate"][1], r["estimate"][3]
    out = sp.robustness_report(d, "y ~ x1 + x2", x="x1", extra_controls=["xneg"])
    table = out.results_df
    text = out.summary()
    est = table["estimate"]
    assert est.iloc[0] == pytest.approx(base, rel=1e-10)
    assert np.abs(est / other - 1).min() < 1e-10
    change = 100 * (est / base - 1).abs().max()
    assert f"Max % change from baseline: {change:.1f}%" in text
    assert f"[{est.min():.4f}, {est.max():.4f}]" in text
    assert f"({(table['pvalue'] < 0.05).sum()}/{len(table)})" in text
