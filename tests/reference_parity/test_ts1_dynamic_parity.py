"""ADL regressions, the BDS test, ACD and the conditional multinomial model
against R and Stata, from frozen fixtures.

* ``sp.ardl`` against R ``dynlm`` (with ``sandwich``) and ``ARDL``, Stata
  ``regress`` with lag operators, ``newey`` and SSC ``ardl``, on the
  committed ``dynamic_modelling.csv``;
* ``sp.bds`` against R ``tseries::bds.test`` and the Stata Journal ``bds``
  (st0636) on the ``ret`` column of the same file;
* ``sp.acd`` against R ``ACDm::acdFit`` on ``ts1_dur.csv``;
* ``sp.multinomial_acm`` against Stata ``mlogit`` (order (0, 0), three
  states, ``ts1_states.csv``) and against the likelihood of R ``glarma``
  (two states, order (1, 1), the ``binary`` column of
  ``nonlinear_ts_data.csv``).

References: ``_fixtures/ts1_R.json`` (``_generate_ts1_R.R``) and
``_fixtures/ts1_Stata.csv`` (``_generate_ts1_Stata.do``), both with
versions. No R or Stata is needed to run the tests.

Tolerances
----------
* 1e-10 relative for least squares and its covariance estimators, and for
  the BDS statistics: closed forms on the same numbers (observed below
  1e-12).
* ACD and the two-state ACM are maxima of a likelihood found by different
  optimisers; each tolerance is stated where it is used.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.timeseries import acm_multinomial as acm_core

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "ts1_R.json").read_text(encoding="utf-8"))
_st = pd.read_csv(FIX / "ts1_Stata.csv", float_precision="round_trip")
STATA = {
    str(k): g.sort_values("pos")["value"].to_numpy() for k, g in _st.groupby("item")
}
DM = pd.read_csv(FIX / "dynamic_modelling.csv", float_precision="round_trip")
EXACT = 1e-10


def _growth() -> pd.DataFrame:
    g = pd.DataFrame({"dg": DM["gdp"].diff(), "x": DM["x"], "r": DM["ret"]})
    return g.dropna().reset_index(drop=True)


def _stata_order(v: np.ndarray) -> np.ndarray:
    """Stata lists the constant last, StatsPAI and R first."""
    return np.r_[v[-1], v[:-1]]


# ---------------------------------------------------------------------- ardl

ADL = {
    # dynlm(dg ~ L(dg, 1:3))
    "ar3": dict(x=None, lags=3),
    # dynlm(dg ~ L(dg, 1:2) + L(x, 1:2) + L(r, 1))
    "adl_212": dict(x=["x", "r"], lags=2, x_lags={"x": 2, "r": 1}),
    # dynlm(dg ~ L(dg, 1:2) + L(x, 0:1) + L(r, 0:2))
    "adl_contemp": dict(
        x=["x", "r"], lags=2, x_lags={"x": 1, "r": 2}, contemporaneous=True
    ),
}


def _fit(key: str, **kw):
    spec = dict(ADL[key])
    return sp.ardl(_growth(), "dg", spec.pop("x"), **spec, **kw)


@pytest.mark.parametrize("key", sorted(ADL))
def test_ardl_matches_dynlm(key):
    ref = R["ardl"][key]
    fit = _fit(key, vce="nonrobust")
    np.testing.assert_allclose(fit.params.to_numpy(), ref["coef"], rtol=EXACT)
    np.testing.assert_allclose(fit.std_errors.to_numpy(), ref["se"], rtol=EXACT)
    assert fit.nobs == ref["nobs"]
    assert fit.ser == pytest.approx(ref["sigma"], rel=EXACT)
    assert fit.rss == pytest.approx(ref["rss"], rel=EXACT)
    assert fit.r2 == pytest.approx(ref["r2"], rel=EXACT)
    assert fit.r2_adj == pytest.approx(ref["r2_adj"], rel=EXACT)
    # sandwich::vcovHC(type = "HC1" / "HC0"); NeweyWest(lag = 4,
    # prewhite = FALSE, adjust = FALSE)
    for vce, col, kw in (
        ("hc1", "se_hc1", {}),
        ("hc0", "se_hc0", {}),
        ("hac", "se_nw4", {"hac_lags": 4}),
    ):
        se = _fit(key, vce=vce, **kw).std_errors.to_numpy()
        np.testing.assert_allclose(se, ref[col], rtol=EXACT)


def test_ardl_with_a_trend_matches_dynlm():
    # dynlm(dg ~ trend(g) + L(dg, 1:2) + L(x, 1)); R lists the trend second
    ref = R["ardl"]["ar2_x1_trend"]
    fit = sp.ardl(_growth(), "dg", ["x"], lags=2, x_lags=1, trend="ct", vce="nonrobust")
    order = ["Intercept", "_trend", "dg_L1", "dg_L2", "x_L1"]
    np.testing.assert_allclose(fit.params[order].to_numpy(), ref["coef"], rtol=EXACT)
    np.testing.assert_allclose(fit.std_errors[order].to_numpy(), ref["se"], rtol=EXACT)


@pytest.mark.parametrize(
    "item, key, vce",
    [
        ("reg_ar3", "ar3", "nonrobust"),  # regress dg L(1/3).dg
        ("reg_ar3_hc1", "ar3", "hc1"),  # ..., vce(robust)
        ("reg_adl_212", "adl_212", "nonrobust"),
        ("reg_adl_212_hc1", "adl_212", "hc1"),
        ("reg_adl_contemp", "adl_contemp", "nonrobust"),
        ("ardl_212", "adl_contemp", "nonrobust"),  # ssc ardl dg x r, lags(2 1 2)
    ],
)
def test_ardl_matches_stata_regress_and_ssc_ardl(item, key, vce):
    fit = _fit(key, vce=vce)
    np.testing.assert_allclose(
        fit.params.to_numpy(), _stata_order(STATA[f"{item}_b"]), rtol=EXACT
    )
    np.testing.assert_allclose(
        fit.std_errors.to_numpy(), _stata_order(STATA[f"{item}_se"]), rtol=EXACT
    )


def test_ardl_fit_statistics_match_stata():
    # e(rmse), e(r2), e(r2_a), e(rss), e(N) of the ADL(2, 1, 2)
    rmse, r2, r2_a, rss, n = STATA["reg_adl_contemp_fit"]
    fit = _fit("adl_contemp", vce="nonrobust")
    got = [fit.ser, fit.r2, fit.r2_adj, fit.rss]
    np.testing.assert_allclose(got, [rmse, r2, r2_a, rss], rtol=EXACT)
    assert fit.nobs == int(n)


def test_ardl_hac_differs_from_stata_newey_by_its_small_sample_factor():
    # newey dg L(1/2).dg L(1/2).x L.r, lag(4) multiplies the Newey-West
    # covariance by n / (n - k); sp.ardl(vce="hac") does not (as
    # sandwich::NeweyWest(adjust = FALSE), matched above)
    fit = _fit("adl_212", vce="hac", hac_lags=4)
    n, k = fit.nobs, len(fit.params)
    np.testing.assert_allclose(
        fit.std_errors.to_numpy() * np.sqrt(n / (n - k)),
        _stata_order(STATA["newey_adl_212_se"]),
        rtol=EXACT,
    )
    np.testing.assert_allclose(
        fit.params.to_numpy(), _stata_order(STATA["newey_adl_212_b"]), rtol=EXACT
    )


def test_ardl_long_run_matches_r_ardl_and_stata_ardl_ec():
    fit = _fit("adl_contemp", vce="nonrobust")
    lr = fit.long_run()
    ref = R["ardl"]["ARDL_212"]
    # ARDL::multipliers(ardl(dg ~ x + r, order = c(2, 1, 2)), type = "lr")
    assert list(ref["lr_term"]) == ["(Intercept)", "x", "r"]
    np.testing.assert_allclose(lr["coef"].to_numpy(), ref["lr_est"], rtol=EXACT)
    np.testing.assert_allclose(lr["std err"].to_numpy(), ref["lr_se"], rtol=EXACT)
    # ssc ardl ..., ec: e(b) is the adjustment coefficient, then LR x and r
    np.testing.assert_allclose(
        lr.loc[["x", "r"], "coef"].to_numpy(), STATA["ardl_212_ec_b"][1:3], rtol=EXACT
    )
    np.testing.assert_allclose(
        lr.loc[["x", "r"], "std err"].to_numpy(),
        STATA["ardl_212_ec_se"][1:3],
        rtol=EXACT,
    )
    # the adjustment coefficient is the sum of the autoregressive ones less 1
    assert fit.params[["dg_L1", "dg_L2"]].sum() - 1 == pytest.approx(
        STATA["ardl_212_ec_b"][0], rel=EXACT
    )


# ----------------------------------------------------------------------- bds


def test_bds_common_sample_matches_tseries():
    # bds.test(ret, m = 5, eps = c(0.5, 1, 1.5, 2) * sd(ret)): a matrix with
    # one row per dimension 2..5 and one column per epsilon
    ref = R["bds"]
    stat = np.asarray(ref["statistic"]).reshape(ref["dim"], order="F")
    pval = np.asarray(ref["p_value"]).reshape(ref["dim"], order="F")
    for j, eps in enumerate(ref["eps"]):
        out = sp.bds(DM, "ret", max_dim=5, epsilon=eps, common_sample=True)
        assert list(out.index) == [2, 3, 4, 5]
        assert (out["nobs"] == ref["n"] - 5 + 1).all()
        np.testing.assert_allclose(out["statistic"], stat[:, j], rtol=EXACT)
        np.testing.assert_allclose(out["pvalue"], pval[:, j], rtol=1e-9)


def _bds_variance(c: float, k: float, m: int) -> float:
    cross = sum(k ** (m - j) * c ** (2 * j) for j in range(1, m))
    return 4.0 * (
        k**m + 2.0 * cross + (m - 1) ** 2 * c ** (2 * m) - m**2 * k * c ** (2 * m - 2)
    )


def test_bds_common_sample_matches_stata_bds_given_its_variance_terms():
    # Stata Journal st0636, `bds ret, m(4)`. Its numerator is the one of
    # tseries (common sample, pairs i < j). Its variance takes the
    # probabilities c and k as averages over all N^2 pairs and N^3 triples
    # of the common sample, self-pairs included, where tseries and StatsPAI
    # average over distinct observations. Both follow from the reported
    # c_1 and k, so the conversion below is exact.
    for i, (eps, m) in enumerate(zip(STATA["bds_eps"], STATA["bds_m"])):
        m = int(m)
        out = sp.bds(DM, "ret", max_dim=4, epsilon=eps, common_sample=True)
        row, k = out.loc[m], out.attrs["k"]
        n = int(row["nobs"])
        assert n == int(STATA["bds_N"][0])
        # the count of close pairs of m-histories
        assert row["c_m"] * n * (n - 1) / 2 == pytest.approx(
            STATA["bds_count"][i], abs=1e-6
        )
        close = row["c_1"] * n * (n - 1) + n  # sum of the row counts
        c_all = close / n**2
        k_all = (k * n * (n - 1) * (n - 2) + 3 * close - 2 * n) / n**3
        se = np.sqrt(_bds_variance(c_all, k_all, m) / n)
        assert se == pytest.approx(STATA["bds_stderr"][i], rel=EXACT)
        stat = (row["c_m"] - row["c_1"] ** m) / se
        assert stat == pytest.approx(STATA["bds_stat"][i], rel=1e-9)


def test_bds_default_keeps_each_dimension_its_own_sample():
    # the default is the statsmodels construction (compared with statsmodels
    # in test_dynamic_modelling_parity.py). At the largest dimension the two
    # constructions use the same histories, and only the one-dimensional
    # integral and the variance terms differ: reversing the series turns
    # "last n - m + 1 observations" into "first n - m + 1", so the
    # numerators agree exactly.
    x = DM["ret"].to_numpy()
    m = 4
    own = sp.bds(x[::-1], max_dim=m).loc[m]
    common = sp.bds(x, max_dim=m, common_sample=True).loc[m]
    assert own["nobs"] == common["nobs"]
    assert own["c_m"] == pytest.approx(common["c_m"], rel=1e-13)
    assert own["c_1"] == pytest.approx(common["c_1"], rel=1e-13)


# ----------------------------------------------------------------------- acd


@pytest.mark.parametrize("dist", ["exponential", "weibull"])
def test_acd_matches_acdm(dist):
    # acdFit(x, model = "ACD", dist = dist, order = c(1, 1)), restarted from
    # its own estimates until its Nelder-Mead search stops improving
    ref = R["acdm"][dist]
    dur = pd.read_csv(FIX / "ts1_dur.csv", float_precision="round_trip")["x"]
    fit = sp.acd(dur, dist=dist, presample="acdm")
    assert fit.n_used == fit.n == len(dur)
    # ACDm's own likelihood (every parameter held fixed), finished by Newton
    # steps and differenced with extrapolation
    assert fit.log_likelihood == pytest.approx(ref["polished_loglik"], rel=1e-12)
    np.testing.assert_allclose(fit.params.to_numpy(), ref["polished"], rtol=1e-9)
    np.testing.assert_allclose(fit.std_errors.to_numpy(), ref["polished_se"], rtol=3e-7)
    # what acdFit itself returns: its simplex stops about 2e-6 below the
    # maximum (its first run 5e-6 below, also recorded), so ours is not lower
    assert fit.log_likelihood >= ref["loglik"] - 1e-9
    assert fit.log_likelihood == pytest.approx(ref["loglik"], abs=1e-5)
    assert ref["loglik"] >= ref["loglik_first_run"]
    coef, se = np.asarray(ref["coef"]), np.asarray(ref["se"])
    # estimates within 1% of a standard error of ACDm's stopping point
    assert np.all(np.abs(fit.params.to_numpy() - coef) <= 0.01 * se)
    # inverse-Hessian standard errors at two points 1e-4 apart: observed
    # 2e-4 (exponential) and 1.3e-3 (weibull, omega)
    np.testing.assert_allclose(fit.std_errors.to_numpy(), se, rtol=3e-3)


# ---------------------------------------------------------- multinomial ACM


def test_multinomial_acm_without_dynamics_matches_stata_mlogit():
    # mlogit s x, baseoutcome(0): e(b) is (x, _cons) for outcome -1, the
    # base, then outcome 1
    df = pd.read_csv(FIX / "ts1_states.csv", float_precision="round_trip")
    fit = sp.multinomial_acm("s", (0, 0), ["x"], data=df, base=0)
    b, se = STATA["mlogit_b"], STATA["mlogit_se"]
    order = ["-1:x", "-1:_cons", "1:x", "1:_cons"]
    # a concave likelihood maximised to convergence on both sides: observed
    # 1.8e-8
    np.testing.assert_allclose(fit.params[order].to_numpy(), b[[0, 1, 4, 5]], rtol=1e-6)
    np.testing.assert_allclose(
        fit.std_errors[order].to_numpy(), se[[0, 1, 4, 5]], rtol=2e-7
    )
    assert fit.log_likelihood == pytest.approx(STATA["mlogit_ll"][0], rel=1e-10)


def _binary() -> np.ndarray:
    data = pd.read_csv(FIX / "nonlinear_ts_data.csv", float_precision="round_trip")
    return data["binary"].dropna().to_numpy(dtype=float)


def test_two_state_acm_likelihood_is_the_glarma_likelihood():
    # glarma::glarmaBinomialIdentity(delta = (c / (1 - b), b, a - b))$ll at
    # five points (c, a, b); the recursion of sp.multinomial_acm at the same
    # points. Sums of 1200 logs: rounding only.
    y = _binary()
    ref = R["acm_two_state"]
    s = np.where(y == 1, 0, 1).astype(np.int64)  # the base state is coded last
    pts = np.asarray(ref["points"]).reshape(-1, 3)
    for (c, a, b), ll in zip(pts, ref["loglik_at_points"]):
        eta = acm_core._kernel()(
            s,
            np.full((y.size, 1), c),
            np.array([[[a]]]),
            np.array([[[b]]]),
            np.array([c / (1 - b)]),
        )
        ours = acm_core._log_probabilities(eta)[np.arange(y.size), s].sum()
        assert ours == pytest.approx(ll, rel=1e-12)


def test_two_state_acm_maximum_matches_the_maximum_of_the_glarma_likelihood():
    # R side: optim(BFGS) on glarma's likelihood in (c, a, b), finished with
    # Newton steps on numDeriv derivatives (gradient below 2e-7), standard
    # errors from numDeriv::hessian. glarma's own Newton-Raphson does not
    # converge on this model (its error message is in the fixture).
    ref = R["acm_two_state"]
    fit = sp.multinomial_acm(_binary(), base=0)
    assert ref["glarma_own_nr"]["error"] != ""
    assert fit.log_likelihood == pytest.approx(ref["optim_loglik"], abs=1e-8)
    # observed 6e-8 relative
    np.testing.assert_allclose(fit.params.to_numpy(), ref["optim_par"], rtol=1e-6)
    np.testing.assert_allclose(fit.std_errors.to_numpy(), ref["optim_se"], rtol=2e-7)


def test_reference_versions_are_recorded():
    need = {"R", "dynlm", "ARDL", "sandwich", "tseries", "ACDm", "glarma"}
    assert need <= set(R["versions"])
    assert STATA["version"][0] == 18
