"""Time-series identification, forecast-comparison, mixed-frequency and
panel / global VAR tools against R and Stata on the same bytes.

Data: ``_fixtures/dec20_ts2_*.csv`` (written once by
``_generate_dec20_ts2_data.py``, every value rounded to 8 decimals).
References, all run as black boxes and frozen at full double precision:

* ``_fixtures/dec20_ts2_R.json`` from ``_generate_dec20_ts2_R.R`` (R 4.5.2;
  TSA 1.3.1, NTS 1.1.3, MTS 1.2.1, midasr 0.9, panelvar 0.5.6, forecastdom
  0.1.1, murphydiagram 0.12.2, GVARX 1.4, MSTest 0.1.9, vars, urca);
* ``_fixtures/dec20_ts2_Stata.txt`` from ``_generate_dec20_ts2_Stata.do``
  (Stata 18 MP: ``newey``, ``regress``, ``mswitch dr``, ``var``, ``test``).

No R or Stata is needed to run the tests.

Tolerances, and why each is what it is:

* ``EXACT = 1e-9`` relative: closed forms and least squares run on the same
  numbers (autocorrelations, F tests, portmanteau statistics, GMM with a
  closed-form solution, VAR and VARX* coefficients, HAC variances).
* ``1e-6``: quantities behind an iterative optimiser on the reference side
  (``arima0`` inside ``BoxCox.ar``, BFGS inside ``midas_r``), where the
  reference stops at its own convergence criterion. The objective values
  agree far more closely and ours is never worse; both facts are asserted.
* four significant digits where the reference returns a rounded number
  (``TSA::Tsay.test``, ``NTS::F.test``); the same statistic is also checked
  at ``EXACT`` against the two ``lm`` fits that define it.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "dec20_ts2_R.json").read_text(encoding="utf-8"))
STATA = {
    line.split()[0]: float(line.split()[1])
    for line in (FIX / "dec20_ts2_Stata.txt").read_text(encoding="utf-8").splitlines()
    if not line.startswith(("stata_version", "born_date"))
}
EXACT = 1e-9


def _csv(name: str) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # pandas 3 deprecates the argument
        return pd.read_csv(FIX / f"dec20_ts2_{name}.csv", float_precision="round_trip")


def arr(x) -> np.ndarray:
    """A JSON array as floats; jsonlite writes a missing value as "NA"."""
    return np.array(
        (
            [[np.nan if v in ("NA", None) else v for v in row] for row in x]
            if x and isinstance(x[0], list)
            else [np.nan if v in ("NA", None) else v for v in x]
        ),
        dtype=float,
    )


def close(a, b, rtol=EXACT, atol=0.0):
    np.testing.assert_allclose(np.asarray(a, float), np.asarray(b, float), rtol, atol)


def signif4(x: float) -> float:
    return float(f"{x:.4g}")


@pytest.fixture(scope="module")
def uni():
    return _csv("uni")


@pytest.fixture(scope="module")
def err():
    return _csv("errors")


@pytest.fixture(scope="module")
def multi():
    return _csv("multi")[["r1", "r2", "r3"]]


# ---------------------------------------------------------------- TSA::eacf
def test_eacf_matches_tsa(uni):
    res = sp.eacf(uni["arma11"], ar_max=5, ma_max=8)
    # iterated least squares on the same series: rounding only
    close(res.table.to_numpy(), arr(R["eacf"]["table"]), atol=1e-11)
    assert res.symbol.to_numpy().tolist() == R["eacf"]["symbol"]


def test_eacf_default_orders_match_tsa(uni):
    res = sp.eacf(uni["bilinear"])
    ref = arr(R["eacf_default"]["table"])
    assert res.table.shape == ref.shape == (8, 14)
    # the last rows filter the series eight times; errors accumulate to 1e-9
    close(res.table.to_numpy(), ref, atol=1e-9)
    assert res.symbol.to_numpy().tolist() == R["eacf_default"]["symbol"]


# ----------------------------------------------------------- TSA::BoxCox.ar
def test_boxcox_ar_yule_walker_matches_tsa(uni):
    ref = R["boxcox"]["yw"]
    res = sp.boxcox_ar(uni["positive"], method="yule-walker")
    close(res.loglik.index.to_numpy(), ref["lambda"], atol=1e-12)
    close(res.loglik.to_numpy(), ref["loglike"])  # closed form
    assert res.mle == pytest.approx(ref["mle"], abs=1e-12)
    assert res.ci == pytest.approx(tuple(ref["ci"]), abs=1e-12)


def test_boxcox_ar_on_a_finer_grid_matches_tsa(uni):
    ref = R["boxcox"]["yw_grid"]
    res = sp.boxcox_ar(uni["positive"], lambdas=ref["lambda"], method="yule-walker")
    close(res.loglik.to_numpy(), ref["loglike"])
    assert res.mle == pytest.approx(ref["mle"], abs=1e-12)
    assert res.ci == pytest.approx(tuple(ref["ci"]), abs=1e-12)


def test_boxcox_ar_mle_matches_tsa(uni):
    ref = R["boxcox"]["mle"]
    res = sp.boxcox_ar(uni["positive"])
    assert res.order_max == R["boxcox"]["log_order_mle"]
    got, want = res.loglik.to_numpy(), np.asarray(ref["loglike"])
    # R's arima0 stops at its own criterion, a little below the maximum:
    # the profile agrees to 1e-6 and ours is never lower
    close(got, want, rtol=1e-6)
    assert np.all(got >= want - 1e-9 * np.abs(want))
    assert res.mle == pytest.approx(ref["mle"], abs=1e-12)
    assert res.ci == pytest.approx(tuple(ref["ci"]), abs=1e-12)


# ------------------------------------------------ Keenan and Tsay F tests
@pytest.mark.parametrize("key, order", [("auto", None), ("order3", 3), ("order1", 1)])
def test_keenan_matches_tsa(uni, key, order):
    """``TSA::Keenan.test`` fits the autoregression without an intercept."""
    ref = R["keenan"][key]
    res = sp.keenan_test(uni["bilinear"], order=order, constant=False)
    assert res.order == ref["order"]
    close(res.statistic, ref["test.stat"])
    close(res.pvalue, ref["p.value"], rtol=1e-7)  # a tail area near 1e-12


@pytest.mark.parametrize("ref", R["keenan_lm"])
def test_keenan_with_intercept_is_the_f_test_of_the_squared_fit(uni, ref):
    """The default (``constant=True``): ``anova`` of the autoregression
    against the autoregression plus its squared fitted value."""
    res = sp.keenan_test(uni["bilinear"], order=ref["order"])
    close(res.statistic, ref["stat"])
    close(res.pvalue, ref["p"], rtol=1e-7)
    assert tuple(res.df) == (ref["df1"], ref["df2"])


@pytest.mark.parametrize("ref", R["tsay_lm"])
def test_tsay_is_the_f_test_of_the_lag_products(uni, ref):
    res = sp.tsay_test(uni["bilinear"], order=ref["order"])
    close(res.statistic, ref["stat"])
    close(res.pvalue, ref["p"], rtol=1e-7)
    assert tuple(res.df) == (ref["df1"], ref["df2"])


@pytest.mark.parametrize("key, order", [("auto", None), ("order3", 3), ("order5", 5)])
def test_tsay_matches_tsa_to_its_four_digits(uni, key, order):
    ref = R["tsay"][key]
    res = sp.tsay_test(uni["bilinear"], order=order)
    assert res.order == ref["order"]
    assert signif4(res.statistic) == ref["test.stat"]
    assert signif4(res.pvalue) == ref["p.value"]


@pytest.mark.parametrize("ref", R["nts_ftest"])
def test_tsay_with_selected_lags_matches_nts_to_its_four_digits(uni, ref):
    res = sp.tsay_test(uni["bilinear"], order=ref["order"], min_abs_t=ref["thres"])
    assert signif4(res.statistic) == ref["stat"]
    assert signif4(res.pvalue) == ref["p"]


# --------------------------------------------------------------- NTS::PRnd
def _pena_rodriguez(x: np.ndarray, m: int, nts: bool) -> tuple:
    """The normalised log-determinant statistic written out from its
    definition (numpy only). ``D ~ Gamma(a, b)`` approximately, so
    ``D ** (1/lam)`` has standard deviation ``(a/b) ** (1/lam) / (lam
    sqrt(a))`` and the standardised statistic carries ``lam * sqrt(a)``.

    ``nts=True`` applies the two departures of ``NTS::PRnd`` 1.1.3: the
    autocorrelation, not its square, is scaled by ``(n + 2) / (n - k)``,
    and the multiplier is ``lam / sqrt(a)``."""
    n = x.size
    xc = x - x.mean()
    r = np.array([xc[k:] @ xc[: n - k] for k in range(1, m + 1)]) / (xc @ xc)
    k = np.arange(1, m + 1)
    scale = (n + 2) / (n - k)
    r = r * scale if nts else r * np.sqrt(scale)
    corr = np.eye(m + 1)
    for j in range(1, m + 1):
        corr += r[j - 1] * (np.eye(m + 1, k=j) + np.eye(m + 1, k=-j))
    d = -n / (m + 1) * np.linalg.slogdet(corr)[1]
    a = 3 * (m + 1) * m**2 / (2 * (2 * m * (2 * m + 1)))
    b = 3 * (m + 1) * m / (2 * m * (2 * m + 1))
    lam = 1 / (
        1
        - 2
        * (m / 2)
        * (m * m / (4 * (m + 1)))
        / (3 * (m * (2 * m + 1) / (6 * (m + 1))) ** 2)
    )
    centre = (a / b) ** (1 / lam) * (1 - (lam - 1) / (2 * a * lam**2))
    mult = lam / np.sqrt(a) if nts else lam * np.sqrt(a)
    return (a / b) ** (-1 / lam) * mult * (d ** (1 / lam) - centre), lam, a


@pytest.mark.parametrize("ref", R["prnd"])
def test_prnd_differs_from_nts_by_two_located_departures(uni, ref):
    """``NTS::PRnd`` prints another number. The formula above gives NTS's
    statistic with its two departures and ours without them, so the whole
    gap is located: NTS's standardisation divides by the gamma shape where
    it should multiply (its statistic has standard deviation ``1 / shape``
    under independence, not 1)."""
    x = uni["bilinear"].to_numpy()
    theirs, lam, _ = _pena_rodriguez(x, ref["lags"], nts=True)
    close(lam, ref["lambda"])
    close(theirs, ref["stat"])
    mine, _, shape = _pena_rodriguez(x, ref["lags"], nts=False)
    res = sp.prnd_test(x, lags=ref["lags"])
    close(res.statistic, mine)
    close(res.shape, shape)


# ------------------------------------------------------ MTS::mq, MarchTest
# MTS computes its p-values as 1 - pchisq(), which is exact to about 1e-16 in
# absolute terms only (it prints 0 for 5e-17); ours is the survival function.
P_ATOL = 1e-13


def test_mq_matches_mts(multi):
    ref = arr(R["mq"]["raw"])  # columns m, Q(m), df, p-value
    q = sp.mq(multi, lags=6)
    close(q["Q"].to_numpy(), ref[:, 1])
    assert q["df"].tolist() == ref[:, 2].tolist()
    close(q["p"].to_numpy(), ref[:, 3], rtol=1e-7, atol=P_ATOL)


def test_mq_on_var_residuals_with_adjusted_degrees_of_freedom(multi):
    fit = sp.var(multi, ["r1", "r2", "r3"], lags=2)
    # the residuals are those of vars::VAR to rounding
    close(fit.residuals.to_numpy()[:2], arr(R["var2_resid_head"]), rtol=1e-8)
    ref = arr(R["mq"]["var2_resid"])
    q = sp.mq(fit.residuals, lags=6, adj=18)
    close(q["Q"].to_numpy(), ref[:, 1], rtol=1e-8)
    assert q["df"].tolist() == ref[:, 2].tolist()
    close(q["p"].to_numpy(), ref[:, 3], rtol=1e-7, atol=P_ATOL)


def test_mq_of_one_series(multi):
    ref = arr(R["mq"]["one"])
    q = sp.mq(multi["r1"], lags=4)
    close(q["Q"].to_numpy(), ref[:, 1])
    close(q["p"].to_numpy(), ref[:, 3], rtol=1e-7, atol=P_ATOL)


@pytest.mark.parametrize("key", ["raw5", "raw10", "two"])
def test_march_test_matches_mts(multi, key):
    ref = R["march"][key]
    x = multi[["r1", "r2"]] if key == "two" else multi
    t = sp.march_test(x, lags=ref["lags"])
    assert list(t.index) == ["Q(m)", "rank", "Q_k(m)", "robust"]
    close(t["statistic"].to_numpy(), ref["stat"])
    close(t["p"].to_numpy(), ref["p"], rtol=1e-7, atol=P_ATOL)


def test_march_test_on_var_residuals(multi):
    ref = R["march"]["resid4"]
    fit = sp.var(multi, ["r1", "r2", "r3"], lags=2)
    t = sp.march_test(fit.residuals, lags=4)
    close(t["statistic"].to_numpy(), ref["stat"], rtol=1e-8)
    close(t["p"].to_numpy(), ref["p"], rtol=1e-7, atol=P_ATOL)


# ------------------------------------------------------------------ midasr
@pytest.fixture(scope="module")
def mixed():
    return _csv("high"), _csv("low")


@pytest.mark.parametrize(
    "key, column, lags", [("x12", "x", 12), ("x4", "x", 4), ("z7", "z", 7)]
)
def test_midas_lags_matches_mls(mixed, key, column, lags):
    """``mls(x, 0:(k-1), 3)``. ``mls`` blanks a whole low-frequency row
    when any of its lags precedes the data; ours blanks those lags only."""
    high, _ = mixed
    ref = arr(R["mls"][key])
    ours = sp.midas_lags(high[column], m=3, lags=lags, name=column)
    assert ours.shape == ref.shape
    assert list(ours.columns) == [f"{column}_{i}" for i in range(1, lags + 1)]
    full = ~np.isnan(ref).any(axis=1)
    assert np.array_equal(full, ~ours.isna().any(axis=1).to_numpy())
    assert np.array_equal(ours.to_numpy()[full], ref[full])  # copies, no arithmetic


def _midas_frame(mixed):
    high, low = mixed
    lx = sp.midas_lags(high["x"], m=3, lags=12)
    lz = sp.midas_lags(high["z"], m=3, lags=6, name="z")
    frame = pd.concat([lx, lz], axis=1)
    frame["y"], frame["y2"] = low["y"].to_numpy(), low["y2"].to_numpy()
    return frame, list(lx.columns), list(lz.columns)


@pytest.mark.parametrize(
    "key, kwargs",
    [
        ("nealmon2", {"n_theta": 2}),
        ("nealmon1", {"n_theta": 1}),
        ("nbeta", {"weights": "nbeta"}),
    ],
)
def test_midas_matches_midasr(mixed, key, kwargs):
    ref = R["midas"][key]
    frame, xcols, _ = _midas_frame(mixed)
    fit = sp.midas(frame, "y", xcols, **kwargs)
    assert fit.n_obs == ref["n"]
    # the least-squares criterion is the common ground: BFGS on the R side
    # stops within 1e-6 of the minimiser, and never below our criterion
    assert fit.ssr == pytest.approx(ref["ssr"], rel=1e-10)
    assert fit.ssr <= ref["ssr"] * (1 + 1e-12)
    close(fit.params.to_numpy(), ref["coef"], rtol=1e-6)
    close(fit.std_errors.to_numpy(), ref["se"], rtol=1e-6)


def test_midas_with_two_regressors_matches_midasr(mixed):
    ref = R["midas"]["two"]
    frame, xcols, zcols = _midas_frame(mixed)
    fit = sp.midas(frame, "y2", {"x": xcols, "z": zcols})
    assert fit.n_obs == ref["n"]
    assert fit.ssr == pytest.approx(ref["ssr"], rel=1e-10)
    assert fit.ssr <= ref["ssr"] * (1 + 1e-12)
    close(fit.params.to_numpy(), ref["coef"], rtol=1e-6)
    close(fit.std_errors.to_numpy(), ref["se"], rtol=1e-6)


def test_unrestricted_midas_is_lm_on_mls(mixed):
    ref = R["midas"]["umidas"]
    frame, xcols, _ = _midas_frame(mixed)
    fit = sp.midas(frame, "y", xcols[:6], weights="umidas")
    assert fit.n_obs == ref["n"]
    close(fit.params.to_numpy(), ref["coef"])
    close(fit.std_errors.to_numpy(), ref["se"])


# ---------------------------------------------------------------- panelvar
@pytest.mark.parametrize(
    "key, kwargs",
    [
        ("fod_two", {}),
        ("fod_one", {"steps": "onestep"}),
        ("fd_two", {"transformation": "fd"}),
        ("fd_one", {"transformation": "fd", "steps": "onestep"}),
        ("fod_max3", {"max_instr_lags": 3}),
        ("lag2_collapse", {"lags": 2, "max_instr_lags": 2, "collapse": True}),
    ],
)
def test_panel_var_gmm_matches_panelvar(key, kwargs):
    """``pvargmm(system_instruments = FALSE, min_instr_dependent_vars = 2)``;
    ``max_instr_lags = L`` is ``max_instr_dependent_vars = L + 1``. R holds
    one row per equation, ours one column."""
    ref = R["panelvar"][key]
    fit = sp.panel_var(_csv("panel"), ["y1", "y2"], "id", "year", **kwargs)
    step = "first" if kwargs.get("steps") == "onestep" else "second"
    close(fit.coefs.to_numpy().T, arr(ref[step]))
    # robust one-step and Windmeijer two-step standard errors
    close(fit.std_errors.to_numpy().T, arr(ref[f"se_{step}"]), rtol=1e-8)
    assert (fit.n_obs, fit.n_groups) == (ref["n"], ref["groups"])
    if ref["J_df"] == 0:
        assert fit.hansen is None  # exactly identified: nothing to test
    elif step == "second":
        close(fit.hansen["statistic"], ref["J"], rtol=1e-8)
        assert fit.hansen["df"] == ref["J_df"]
        close(fit.hansen["pvalue"], ref["J_p"], rtol=1e-7)


# ------------------------------------------------------------- Clark-West
def test_clark_west_matches_forecastdom(err):
    """``forecastdom::cw_test`` with the small model forecasting zero."""
    res = sp.clark_west("e1", "e2", data=err)
    close(res["statistic"], R["cw"]["stat"])
    close(res["pvalue"], R["cw"]["p"], rtol=1e-8)
    assert res["n_obs"] == R["cw"]["n"]


@pytest.mark.parametrize("lags, kwargs", [(0, {}), (3, {"h": 4})])
def test_clark_west_is_the_t_ratio_of_stata_newey(err, lags, kwargs):
    res = sp.clark_west(err["e1"], err["e2"], **kwargs)
    assert res["hac_lags"] == lags
    close(res["mean_adjusted"], STATA[f"cw.lag{lags}.b"])
    close(res["se"], STATA[f"cw.lag{lags}.se"])
    close(res["statistic"], STATA[f"cw.lag{lags}.t"])


# -------------------------------------------------------- Giacomini-White
@pytest.mark.parametrize("power", [1, 2])
def test_gw_test_is_n_r2_of_stata_regress(err, power):
    """The one-step statistic of Giacomini and White is ``n`` times the
    uncentred R-squared of a constant on ``Z_t = h_{t-1} d_t``."""
    res = sp.gw_test("e1", "e2", data=err, power=power)
    close(res["statistic"], STATA[f"gw.lag.p{power}.stat"])
    close(res["pvalue"], STATA[f"gw.lag.p{power}.p"], rtol=1e-8)
    assert (res["n_obs"], res["df"]) == (STATA[f"gw.lag.p{power}.n"], 2)
    const = sp.gw_test(err["e1"], err["e2"], power=power, instruments="constant")
    close(const["statistic"], STATA[f"gw.const.p{power}.stat"])
    close(const["pvalue"], STATA[f"gw.const.p{power}.p"], rtol=1e-8)


def test_gw_test_with_an_outside_instrument(err):
    """``h_{t-1} = (1, x_{t-1})``: row ``t`` of the instruments holds what
    was known when the forecast for ``t`` was made."""
    h = np.column_stack([np.ones(len(err) - 1), err["x"].to_numpy()[:-1]])
    res = sp.gw_test(err["e1"].iloc[1:], err["e2"].iloc[1:], instruments=h)
    close(res["statistic"], STATA["gw.x.stat"])
    assert res["n_obs"] == STATA["gw.x.n"]


def _bartlett(z: np.ndarray, lags: int) -> np.ndarray:
    """Newey-West long-run covariance of the columns of ``z``, demeaned."""
    z = z - z.mean(0)
    n = len(z)
    s = z.T @ z / n
    for j in range(1, lags + 1):
        g = z[j:].T @ z[:-j] / n
        s += (1 - j / (lags + 1)) * (g + g.T)
    return s


def test_gw_test_differs_from_forecastdom_by_its_hac_variance(err):
    """``forecastdom::gw_test`` (0.1.1) is not the same statistic: it puts
    a demeaned Newey-West variance with five lags where Giacomini and
    White's one-step statistic has ``mean(Z Z')``. With its variance in
    the quadratic form, our moments give its numbers."""
    d = (err["e1"] ** 2 - err["e2"] ** 2).to_numpy()
    ref = R["gw_forecastdom"]
    for z, key in (
        (d[:, None], "const_se"),
        (np.column_stack([d[1:], d[:-1] * d[1:]]), "lag_se"),
    ):
        n, zbar = len(z), z.mean(0)
        stat = n * zbar @ np.linalg.solve(_bartlett(z, 5), zbar)
        close(stat, ref[key]["stat"])
        ours = sp.gw_test(
            err["e1"],
            err["e2"],
            instruments="constant" if key == "const_se" else "lag",
        )
        close(ours["statistic"], n * zbar @ np.linalg.solve(z.T @ z / n, zbar))
        assert ours["n_obs"] == ref[key]["n"] == n


# ------------------------------------------------------- fluctuation test
@pytest.mark.parametrize("ref", R["fluctuation"])
def test_fluctuation_path_matches_murphydiagram(err, ref):
    """``murphydiagram::fluctuation_test`` estimates the long-run variance
    from the raw cross-products (no demeaning) and multiplies it by
    ``P / (P - 1)``: ``demean=False`` and that factor give its path."""
    P = len(err)
    res = sp.fluctuation_test(
        err["e1"],
        err["e2"],
        window=round(ref["mu"] * P),
        hac_lags=ref["lag"],
        demean=False,
    )
    assert (res["path"].index.to_numpy() + 1).tolist() == ref["time"]
    close(res["path"].to_numpy() * np.sqrt((P - 1) / P), ref["path"])


def test_fluctuation_path_with_absolute_loss(err):
    ref = R["fluctuation_abs"]
    P = len(err)
    res = sp.fluctuation_test(
        err["e1"], err["e2"], power=1, window=48, hac_lags=ref["lag"], demean=False
    )
    close(res["path"].to_numpy() * np.sqrt((P - 1) / P), ref["path"])


def test_fluctuation_default_variance_is_the_demeaned_one(err):
    """The default subtracts the mean: the two long-run variances differ by
    the squared mean times the sum of the Bartlett weights."""
    d = (err["e1"] ** 2 - err["e2"] ** 2).to_numpy()
    P, lags = len(d), 3
    a = sp.fluctuation_test(loss_diff=d, window=40, hac_lags=lags)
    b = sp.fluctuation_test(loss_diff=d, window=40, hac_lags=lags, demean=False)
    extra = 1.0 + 2.0 * sum(
        (1 - j / (lags + 1)) * (P - j) / P for j in range(1, lags + 1)
    )
    # sum_t (d_t - m)(d_{t-j} - m) = sum_t d_t d_{t-j} - m (S_a + S_b) + (P-j) m^2
    m = d.mean()
    cross = sum(
        (1 - j / (lags + 1)) * m * (d[j:].sum() + d[:-j].sum() - 2 * (P - j) * m) / P
        for j in range(1, lags + 1)
    )
    assert b["lrvar"] == pytest.approx(
        a["lrvar"] + m * m * extra + 2 * cross, rel=1e-12
    )
    close(a["path"] * np.sqrt(a["lrvar"]), b["path"] * np.sqrt(b["lrvar"]), rtol=1e-12)


@pytest.mark.parametrize(
    "alpha, mu",
    [(0.05, 0.1), (0.05, 0.3), (0.05, 0.5), (0.05, 0.9), (0.1, 0.2), (0.1, 0.7)],
)
def test_fluctuation_critical_values_are_near_the_published_table(err, alpha, mu):
    """Giacomini and Rossi's Table 1, as returned by ``murphydiagram``. The
    table and our value are two simulations of the same limit; ours uses a
    finer grid and is above the table by 1 to 2 percent at every entry."""
    tab = next(t for t in R["fluctuation_cv"] if t["alpha"] == alpha)
    ref = tab["cv"][tab["mu"].index(mu)]
    P = len(err)
    cv = sp.fluctuation_test(err["e1"], err["e2"], window=round(mu * P), alpha=alpha)[
        "critical_value"
    ]
    assert 0.0 <= cv / ref - 1.0 <= 0.025


# ------------------------------------------------------------------- GVARX
def _gvar_fit(p: int):
    long = _csv("global")
    w = pd.read_csv(FIX / "dec20_ts2_weights.csv").set_index("unit")
    # GVARX loses 2 p periods at the start (p + 1 for its foreign block and
    # the lags of the stacked data); ours loses max(lags, foreign_lags)
    return sp.gvar(
        long[long["period"] > p],
        ["gdp", "inf"],
        w,
        id="unit",
        time="period",
        lags=p,
        foreign_lags=p,
    )


@pytest.mark.parametrize("p", [1, 2])
def test_gvar_unit_models_match_gvarx(p):
    ref = R["gvar"][f"p{p}"]
    fit = _gvar_fit(p)
    assert fit.n_obs == ref["n"]
    k = None
    rename = {"const": "_cons"}
    for u, unit in enumerate(["AA", "BB", "CC", "DD"]):
        for var in ("gdp", "inf"):
            eq = ref["equations"][u][f"{unit}.{var}"]
            for term, b, se in zip(eq["terms"], eq["b"], eq["se"]):
                # 'AA.gdp.L1' -> 'L1.gdp'; 'F.gdp.Lag0' -> 'gdp*';
                # 'F.gdp.Lag1' -> 'L1.gdp*'
                parts = term.split(".")
                if term in rename:
                    name = rename[term]
                elif parts[0] == "F":
                    lag = int(parts[2][3:])
                    name = f"{parts[1]}*" if lag == 0 else f"L{lag}.{parts[1]}*"
                else:
                    name = f"{parts[2]}.{parts[1]}"
                key = f"{unit}.{var}:{name}"
                k = len(eq["terms"])
                close(fit.params[key], b)
                # GVARX: residual variance over T - k; ours over T
                factor = np.sqrt(fit.n_obs / (fit.n_obs - k))
                close(fit.std_errors[key] * factor, se)
    close(fit.residuals.to_numpy(), arr(ref["resid"]), atol=1e-10)


@pytest.mark.parametrize("p", [1, 2])
def test_gvar_stacked_matrices_match_gvarx(p):
    """GVARX stores the stacked matrices with equations in columns: its
    ``G0`` and ``G1`` are the transposes of ours."""
    ref = R["gvar"][f"p{p}"]
    fit = _gvar_fit(p)
    close(fit.G0, arr(ref["G0"]).T, atol=1e-12)
    close(fit.G[0], arr(ref["G1"]).T, atol=1e-12)
    if p == 2:
        close(fit.G[1], arr(ref["G2"]).T, atol=1e-12)
    # the reduced form solves the stacked system: G0 F_l = G_l
    for g, f in zip(fit.G, fit.F):
        close(fit.G0 @ f, g, atol=1e-12)


# ------------------------------------------------------ regime-number test
def test_mswitch_lrtest_statistic_matches_stata_and_mstest(uni):
    """The observed statistic is twice the gap between the log likelihoods
    of ``mswitch dr`` with two states and ``regress``. ``MSTest`` reaches
    its two-regime fit by EM and stops below the maximum of the likelihood,
    so its statistic is lower by a few parts in 10,000."""
    y = uni["msw"].to_numpy()[:150]
    res = sp.mswitch_lrtest(y, states=2, reps=1, starts=3, seed=1)
    ll0, ll1 = STATA["ms.n150.ll0"], STATA["ms.n150.ll1"]
    close(res.loglik_null, ll0)
    close(res.loglik_alt, ll1, rtol=1e-8)
    close(res.statistic, 2.0 * (ll1 - ll0), rtol=1e-7)
    ref = R["mstest"]["n150"]
    close(res.loglik_null, ref["ll0"])
    assert 0.0 <= res.statistic - ref["LRT_0"] <= 1e-3 * ref["LRT_0"]


# ------------------------------------------------------ mixed-frequency VAR
def _coef_key(eq: str, term: str) -> str:
    """'x_1.l1' (vars) or 'L1.x1' (Stata) -> ours 'eq:L1.x_1'."""
    if term in ("const", "_cons"):
        return f"{eq}:_cons"
    name, lag = term.rsplit(".l", 1)
    return f"{eq}:L{lag}.{name}"


@pytest.mark.parametrize("p", [1, 2])
def test_mfvar_is_the_var_of_the_stacked_vector_in_r(mixed, p):
    high, low = mixed
    ref = R["mfvar_vars"][f"l{p}"]
    fit = sp.mfvar(high[["x"]], low[["y"]], lags=p, ratio=3, se_df="r")
    assert fit.var_names == ["x_1", "x_2", "x_3", "y"]
    assert fit.n_obs == ref["n"]
    for eq, tab in ref["equations"].items():
        for term, b, se in zip(tab["terms"], tab["b"], tab["se"]):
            close(fit.params[_coef_key(eq, term)], b, rtol=1e-8)
            close(fit.std_errors[_coef_key(eq, term)], se, rtol=1e-8)


@pytest.mark.parametrize("p", [1, 2])
def test_mfvar_matches_stata_var(mixed, p):
    high, low = mixed
    fit = sp.mfvar(high[["x"]], low[["y"]], lags=p, ratio=3)
    assert fit.n_obs == STATA[f"mfvar.l{p}.n"]
    for eq in ("x_1", "x_2", "x_3", "y"):
        s_eq = eq.replace("_", "")
        for v in ("x_1", "x_2", "x_3", "y"):
            for lag in range(1, p + 1):
                tail = f"{s_eq}.L{lag}.{v.replace('_', '')}"
                key = f"{eq}:L{lag}.{v}"
                close(fit.params[key], STATA[f"mfvar.l{p}.b.{tail}"], rtol=1e-8)
                close(fit.std_errors[key], STATA[f"mfvar.l{p}.se.{tail}"], rtol=1e-8)
        close(fit.params[f"{eq}:_cons"], STATA[f"mfvar.l{p}.b.{s_eq}._cons"], rtol=1e-8)
    g = fit.mixed_granger("x", "y")
    close(g["statistic"], STATA[f"mfvar.l{p}.granger_x_y.chi2"], rtol=1e-8)
    close(g["pvalue"], STATA[f"mfvar.l{p}.granger_x_y.p"], rtol=1e-7)
    assert g["df"] == STATA[f"mfvar.l{p}.granger_x_y.df"]


def test_mfvar_with_two_series_at_each_frequency(mixed):
    high, low = mixed
    fit = sp.mfvar(high[["x", "z"]], low[["y", "w"]], ratio=3)
    assert fit.var_names == ["x_1", "x_2", "x_3", "z_1", "z_2", "z_3", "y", "w"]
    for v in fit.var_names:
        key, tail = f"w:L1.{v}", f"w.L1.{v.replace('_', '')}"
        close(fit.params[key], STATA[f"mfvar.big.b.{tail}"], rtol=1e-8)
        close(fit.std_errors[key], STATA[f"mfvar.big.se.{tail}"], rtol=1e-8)
    close(
        fit.mixed_granger("z", "w")["statistic"],
        STATA["mfvar.big.granger_z_w.chi2"],
        rtol=1e-8,
    )
