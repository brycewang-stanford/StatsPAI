"""sp.arfima against Stata 18 ``arfima`` (exact ML, OIM standard errors) and
R longmemo::WhittleEst (Whittle).

Stata 18:
    import delimited fd.csv, clear asdouble; tsset t
    arfima y, ar(1) / arfima z, ma(1) / arfima z, noconstant / arfima y t, ar(1)
R 4.x, longmemo 1.1:
    WhittleEst(d$z, model = "fARIMA", p = 0, q = 0)          # H = d + 1/2
    WhittleEst(d$z, model = "fARIMA", p = 0, q = 1,
               start = list(H = 0.7, AR = numeric(), MA = 0.1))
Data rebuilt by tests/_book_dec05r2_ts_arima_data.fd_frame.
"""

import numpy as np
import pytest

import statspai as sp
from statspai.timeseries._spectral_longmemory import whittle_inputs, whittle_objective

from .._book_dec05r2_ts_arima_data import fd_frame


@pytest.fixture(scope="module")
def d():
    return fd_frame()


# Stata's ml stops at its default tolerance: the estimates agree to ~1e-7
# and the numerical OIM to ~1e-5. Stata's reported log-likelihood sits up to
# 7e-9 relative from the exact Gaussian likelihood as d nears 0.5 (the dense
# Toeplitz check below reproduces ours to 1e-12), hence rel=1e-8.
CASES = {
    "y_ar1": (
        dict(ar=1),
        "y",
        -717.556325658833,
        {
            "const": (10.434148382213, 0.23204353380664),
            "ar.L1": (0.505657506611863, 0.111550671296646),
            "d": (0.152675169402503, 0.100985118702164),
            "sigma2": (1.03141797193674, 0.0652341900553488),
        },
    ),
    "z_ma1": (
        dict(ma=1),
        "z",
        -719.234849774811,
        {
            "const": (-0.16260053330009, 0.3379147820445),
            "ma.L1": (0.241996241455957, 0.0580246753026198),
            "d": (0.279283268104925, 0.0489784851833884),
            "sigma2": (1.03795000201946, 0.0656482257235579),
        },
    ),
    "z_noconstant": (
        dict(trend="n"),
        "z",
        -726.222332771339,
        {
            "d": (0.428945961766371, 0.0380217857181369),
            "sigma2": (1.06457832725542, 0.0673446974064737),
        },
    ),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_exact_ml_matches_stata(d, case):
    kw, col, ll, ref = CASES[case]
    res = sp.arfima(d[col], **kw)
    assert res.log_likelihood == pytest.approx(ll, rel=1e-8)
    for name, (b, se) in ref.items():
        assert res.params[name] == pytest.approx(b, abs=2e-6), name
        assert res.se[name] == pytest.approx(se, rel=5e-5), name


def test_loglik_equals_dense_gaussian(d):
    # Fractional noise: gamma(h) = s2 G(1-2d) G(h+d) / (G(d) G(1-d) G(h+1-d));
    # the exact log-density of N(0, toeplitz(gamma)) evaluated directly
    from scipy.linalg import toeplitz
    from scipy.special import gammaln
    from scipy.stats import multivariate_normal

    z = d["z"].to_numpy()
    res = sp.arfima(z, trend="n")
    dd, s2 = res.params["d"], res.params["sigma2"]
    h = np.arange(z.size)
    g = s2 * np.exp(
        gammaln(1 - 2 * dd)
        + gammaln(h + dd)
        - gammaln(dd)
        - gammaln(1 - dd)
        - gammaln(h + 1 - dd)
    )
    dense = multivariate_normal(np.zeros(z.size), toeplitz(g)).logpdf(z)
    assert res.log_likelihood == pytest.approx(dense, rel=1e-12)


def test_regressor_matches_stata(d):
    res = sp.arfima("y", ar=1, exog=["t"], data=d)
    # arfima y t, ar(1)
    assert res.log_likelihood == pytest.approx(-715.298366193776, rel=1e-9)
    assert res.params["t"] == pytest.approx(-0.0022914941778124, abs=1e-8)
    assert res.params["d"] == pytest.approx(0.055415980836791, abs=2e-6)
    assert res.se["t"] == pytest.approx(0.000985340005034263, rel=5e-5)


@pytest.mark.parametrize(
    "kw, ref",
    [
        (dict(), {"d": 0.944035204773 - 0.5}),
        (dict(ma=1), {"d": 0.788395538132 - 0.5, "ma.L1": 0.235071651889}),
    ],
)
def test_whittle_matches_longmemo(d, kw, ref):
    res = sp.arfima(d["z"], method="whittle", **kw)
    # WhittleEst stops its optim() search at ~1e-4 in the MA coefficient (its
    # criterion minimised to the end gives ours to 1e-8,
    # test_ts1_spectral_longmemory_parity.py); the
    # criterion here is lower than at longmemo's estimates (checked below)
    for name, val in ref.items():
        assert res.params[name] == pytest.approx(val, abs=1e-4), name
    lam, per = whittle_inputs(d["z"].to_numpy())
    q = kw.get("ma", 0)
    theirs = whittle_objective(
        lam, per, np.array([]), np.array([ref["ma.L1"]] if q else []), ref["d"]
    )[0]
    ours = whittle_objective(
        lam,
        per,
        np.array([]),
        np.array([res.params["ma.L1"]] if q else []),
        res.params["d"],
    )[0]
    assert ours <= theirs + 1e-10


def test_whittle_fractional_noise_se_is_closed_form(d):
    res = sp.arfima(d["z"], method="whittle")
    # asymptotic variance of the Whittle d for ARFIMA(0, d, 0): 6 / (pi^2 n)
    assert res.se["d"] == pytest.approx(np.sqrt(6.0 / (np.pi**2 * 500)), rel=1e-9)
