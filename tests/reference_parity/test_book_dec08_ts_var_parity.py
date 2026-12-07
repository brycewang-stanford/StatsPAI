"""Reference parity of sp.mq, sp.march_test and sp.var_autocov (Tsay's MTS
package, version on CRAN December 2026) and of the new VAR diagnostics
against R ``vars``.

Data: the Canada fixture (urca / vars ``Canada``). The R side fitted
``vars::VAR(Canada, p = 2, type = "const")`` on the same series and ran
the commands quoted next to each number. MTS's ``mq`` only prints, so its
table was read by appending ``return(QM)`` to the function body.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
CANADA = pd.read_csv(_FIX / "probe_ts_canada.csv")
# the fixture holds 15 significant digits, R used the full doubles: the
# residuals differ by ~3e-12, hence 1e-8 rather than 1e-12
RTOL = 1e-8


@pytest.fixture(scope="module")
def canada_var():
    return sp.var(CANADA, ["e", "prod", "rw", "U"], lags=2)


def test_mq_matches_mts(canada_var):
    # MTS::mq(resid(v), lag = 6, adj = 32)
    q = sp.mq(canada_var.residuals, lags=6, adj=32)
    expected = [
        7.26715534394953,
        29.55539076422806,
        42.71133652976251,
        57.97255394292581,
        67.52515949487159,
        77.33070161907683,
    ]
    np.testing.assert_allclose(q["Q"].to_numpy(), expected, rtol=RTOL)
    assert q["df"].tolist() == [-16, 0, 16, 32, 48, 64]
    # mq reports p = 1 where df <= K^2 - 1
    assert q.loc[1, "p"] == 1.0 and q.loc[2, "p"] == 1.0
    np.testing.assert_allclose(q.loc[3, "p"], 0.000308823397454971, rtol=1e-6)


def test_mq_univariate_is_ljung_box():
    # MTS::mq(Canada[, "e"], lag = 3)
    q = sp.mq(CANADA["e"], lags=3)
    np.testing.assert_allclose(
        q["Q"], [78.3648624833168, 150.9865528790013, 217.9104947637456], rtol=1e-10
    )


def test_march_test_matches_mts(canada_var):
    # MTS::MarchTest(resid(v), lag = 5)
    t = sp.march_test(canada_var.residuals, lags=5)
    np.testing.assert_allclose(
        t["statistic"],
        [5.87310619350178, 5.87919502296717, 87.7524101321762, 81.9936198520868],
        rtol=RTOL,
    )
    assert t["df"].tolist() == [5, 5, 80, 80]
    # MTS::MarchTest(diff(log(Canada[, c("e", "prod")])), lag = 4)
    dz = np.diff(np.log(CANADA[["e", "prod"]].to_numpy()), axis=0)
    t2 = sp.march_test(dz, lags=4)
    np.testing.assert_allclose(
        t2["statistic"],
        [14.6494161890926, 10.3781503111395, 28.2670108647572, 30.9000135452037],
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        t2["p"],
        [
            0.00548641565405428,
            0.0345174774841928,
            0.0293737977422117,
            0.0138573000814021,
        ],
        rtol=1e-8,
    )


def test_var_autocov_matches_mts_varmacov():
    # MTS::VARMAcov(Phi = matrix(c(.5,.1,-.2,.3,.1,0,0,.2), 2, 4),
    #               Sigma = matrix(c(1,.3,.3,.5), 2, 2), lag = 3, trun = 600)
    phi = [[[0.5, -0.2], [0.1, 0.3]], [[0.1, 0.0], [0.0, 0.2]]]
    g = sp.var_autocov(phi, [[1.0, 0.3], [0.3, 0.5]], lags=3)
    expected = {
        0: [
            [1.35379368535829, 0.400335861850500],
            [0.40033586185050, 0.663466627933738],
        ],
        1: [
            [0.663144078121160, 0.0949210388240821],
            [0.274464334855795, 0.2988419682064642],
        ],
        2: [
            [0.412058540625250, 0.0277257119557983],
            [0.228720880638955, 0.2318380199310950],
        ],
        3: [
            [0.22659950199695, -0.0230126441259117],
            [0.16471498522537, 0.1320923708162012],
        ],
    }
    for lag, mat in expected.items():
        np.testing.assert_allclose(g[lag].to_numpy(), mat, rtol=1e-12)
    # K x Kp layout gives the same answer
    wide = np.hstack([np.asarray(phi[0]), np.asarray(phi[1])])
    np.testing.assert_allclose(
        sp.var_autocov(wide, [[1.0, 0.3], [0.3, 0.5]], lags=1)[1], g[1], rtol=1e-14
    )


def test_var_autocov_refuses_nonstationary():
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="not stationary"):
        sp.var_autocov([[[1.0]]], [[1.0]])


def test_var_arch_test_matches_vars(canada_var):
    # vars::arch.test(v, lags.multi = 5, multivariate.only = TRUE)
    a = canada_var.arch_test(5)
    np.testing.assert_allclose(a.loc[0, "chi2"], 538.889684101022340, rtol=RTOL)
    assert int(a.loc[0, "df"]) == 500
    np.testing.assert_allclose(a.loc[0, "p"], 0.111187202821765, rtol=1e-6)


def test_var_instant_causality_matches_vars(canada_var):
    # vars::causality(v, cause = "rw")$Instant
    ic = canada_var.instant_causality("rw")
    np.testing.assert_allclose(ic["statistic"], 3.27057660534638, rtol=RTOL)
    assert ic["df"] == 3
    # vars::causality(v, cause = c("e", "prod"))$Instant
    ic2 = canada_var.instant_causality(["e", "prod"])
    np.testing.assert_allclose(ic2["statistic"], 27.1914126190183, rtol=RTOL)
    assert ic2["df"] == 4


def test_var_fluctuation_test_matches_vars(canada_var):
    # sctest(stability(v, type = "fluctuation")$stability[[eq]])
    f = canada_var.fluctuation_test()
    np.testing.assert_allclose(
        f["statistic"],
        [2.41221331014067, 1.28591077291366, 1.58408364549594, 3.53121556125056],
        rtol=RTOL,
    )
    np.testing.assert_allclose(
        f["pvalue"],
        [
            0.000158898491880111,
            0.495673092344014,
            0.112935250309236,
            2.65715449643267e-10,
        ],
        rtol=1e-6,
    )
