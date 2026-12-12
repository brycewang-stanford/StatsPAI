"""Spatial GMM and ML against Stata 18 ``spregress`` (Cameron and Trivedi,
*Microeconometrics Using Stata*, chapter 26).

Reference numbers were produced with Stata 18 MP on the same bytes. The
lattice of :func:`_lattice` was written to ``lattice.csv`` (columns ``id y
x1 x2 w1 ... w49``, ``%.17g``) and fitted with::

    import delimited lattice.csv, clear case(preserve) asdouble
    spset id
    spmatrix fromdata W = w*, normalize(none)
    local t tolerance(1e-14) ltolerance(1e-14) nrtolerance(1e-13)
    spregress y x1 x2, gs2sls dvarlag(W)                            // m1
    spregress y x1 x2, gs2sls dvarlag(W) heteroskedastic            // m2
    spregress y x1 x2, gs2sls dvarlag(W) impower(1)                 // m10
    spregress y x1 x2, gs2sls errorlag(W) `t'                       // m3
    spregress y x1 x2, gs2sls errorlag(W) heteroskedastic `t'       // m4
    spregress y x1 x2, gs2sls dvarlag(W) errorlag(W) `t'            // m5
    spregress y x1 x2, gs2sls dvarlag(W) errorlag(W) heteroskedastic `t'  // m6
    spregress y x1 x2, gs2sls dvarlag(W) errorlag(W) impower(1) `t' // m11
    spregress y x1 x2, gs2sls dvarlag(W) errorlag(W) ///
        ivarlag(W: x1 x2) heteroskedastic `t'                       // m9
    spregress y x1 x2, ml dvarlag(W)                                // m7
    spregress y x1 x2, ml errorlag(W)                               // m8

``W`` is rook contiguity divided by 4: not row-standardised, so the row
sums ``W 1`` are not constant and enter the instruments.

Tolerances. The lag-only fits are closed-form 2SLS and agree to 1e-9. With
an error lag Stata minimises the moment objective iteratively, and its
first-step estimate stays about 1e-7 from the stationary point even with
the tolerances above (on m3 the derivative of the objective is -1.4e-8 at
Stata's ``e(rho_2sls)`` and 3e-15 at ours, which solves the cubic
first-order condition exactly). Everything downstream inherits that, so
those fits are compared at 5e-6 (coefficients, standard errors) and 1e-5
(the spatial-error parameter).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

F = "y ~ x1 + x2"


def _lattice(side: int = 7, seed: int = 20261202):
    rng = np.random.default_rng(seed)
    n = side * side
    r = np.repeat(np.arange(side), side)
    c = np.tile(np.arange(side), side)
    W = (
        (np.abs(r[:, None] - r[None, :]) + np.abs(c[:, None] - c[None, :])) == 1
    ).astype(float) / 4.0
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    eps = rng.normal(size=n) * (0.6 + 0.4 * np.abs(x1))
    u = np.linalg.solve(np.eye(n) - 0.4 * W, eps)
    y = np.linalg.solve(np.eye(n) - 0.3 * W, 1.0 + 0.8 * x1 - 0.5 * x2 + u)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2}), W


@pytest.fixture(scope="module")
def lat():
    return _lattice()


def _check(res, ref, rtol=1e-9, rtol_lambda=None):
    """``ref``: name -> (coefficient, standard error) from Stata."""
    for name, (b, se) in ref.items():
        tol = rtol_lambda if (name == "lambda" and rtol_lambda) else rtol
        assert res.params[name] == pytest.approx(b, rel=tol), name
        assert res.std_errors[name] == pytest.approx(se, rel=tol), name


# --------------------------------------------------------------------- #
#  Spatial lag by 2SLS: instruments include the lagged constant
# --------------------------------------------------------------------- #

M1 = {
    "x1": (0.67017529805303477, 0.12311505106112038),
    "x2": (-0.54055043504414946, 0.12372319328486392),
    "const": (0.87840882108266882, 0.31880373448388172),
    "rho": (0.43413256290014424, 0.25759053720461794),
}
M2_SE = {
    "x1": 0.13023318053314761,
    "x2": 0.12269628298987201,
    "const": 0.28415547653633627,
    "rho": 0.24895791016948587,
}
M10 = {
    "x1": (0.66781233524514272, 0.12418340013874603),
    "x2": (-0.53841758497907655, 0.12470716257373234),
    "const": (0.84508248918714202, 0.35416900239750654),
    "rho": (0.4633750221352031, 0.29079155977799942),
}


def test_sar_gmm_matches_spregress_gs2sls(lat):
    df, W = lat
    res = sp.sar_gmm(W, df, F, row_normalize=False, w_lags=2, sig2n_k=False)
    _check(res, M1)
    # [1, x1, x2] and two lags of each: nothing is collinear on this W
    assert res.diagnostics["n_instruments"] == 9
    assert res.diagnostics["n_instruments_dropped"] == 0


def test_sar_gmm_heteroskedastic_matches_spregress(lat):
    df, W = lat
    res = sp.sar_gmm(W, df, F, row_normalize=False, w_lags=2, robust="het")
    _check(res, {k: (M1[k][0], M2_SE[k]) for k in M1})


def test_sar_gmm_impower_1(lat):
    df, W = lat
    res = sp.sar_gmm(W, df, F, row_normalize=False, w_lags=1, sig2n_k=False)
    _check(res, M10)


def test_sar_gmm_sig2n_k_is_a_degrees_of_freedom_factor(lat):
    df, W = lat
    a = sp.sar_gmm(W, df, F, row_normalize=False, w_lags=2)
    b = sp.sar_gmm(W, df, F, row_normalize=False, w_lags=2, sig2n_k=False)
    n, k = len(df), 4
    np.testing.assert_allclose(
        a.std_errors.to_numpy(),
        b.std_errors.to_numpy() * np.sqrt(n / (n - k)),
        rtol=1e-12,
    )
    np.testing.assert_allclose(a.params.to_numpy(), b.params.to_numpy(), rtol=0)


def test_sar_gmm_row_standardised_drops_lagged_constant(lat):
    """With a row-standardised W the lagged constant is the constant: the
    fit is plain 2SLS with instruments [1, x, Wx, W^2 x]."""
    df, W = lat
    res = sp.sar_gmm(W, df, F, w_lags=2)
    assert res.diagnostics["n_instruments"] == 7
    assert res.diagnostics["n_instruments_dropped"] == 2
    Wn = W / W.sum(1, keepdims=True)
    y = df.y.to_numpy()
    X = np.column_stack([np.ones(len(df)), df.x1, df.x2])
    Xnc = X[:, 1:]
    H = np.column_stack([X, Wn @ Xnc, Wn @ Wn @ Xnc])
    D = np.column_stack([X, Wn @ y])
    Dp = H @ np.linalg.lstsq(H, D, rcond=None)[0]
    theta = np.linalg.solve(Dp.T @ D, Dp.T @ y)
    np.testing.assert_allclose(res.params.to_numpy(), theta, rtol=1e-10)


# --------------------------------------------------------------------- #
#  Spatial error and SARAR by GS2SLS with the efficient GMM step
# --------------------------------------------------------------------- #

M3 = {
    "x1": (0.73731039109138996, 0.11295003430729687),
    "x2": (-0.60715440536041865, 0.11374993250769053),
    "const": (1.3691494250927563, 0.097561195489600072),
    "lambda": (-0.27834090143573537, 0.24331804756097719),
}
M4 = {
    "x1": (0.73731039109138996, 0.12162809201095005),
    "x2": (-0.60715440536041865, 0.12448899063177885),
    "const": (1.3691494250927563, 0.097840301592470341),
    "lambda": (-0.27741499437925887, 0.23369426226124471),
}
M5 = {
    "x1": (0.67582010883405053, 0.11117504182811225),
    "x2": (-0.59062355294262692, 0.10407091139776152),
    "const": (0.86066776244291532, 0.22709182161219138),
    "rho": (0.43458685320812407, 0.18599482564808473),
    "lambda": (-0.62350973734762749, 0.28258031723218563),
}
M6 = {
    "x1": (0.67582010883405053, 0.11377659380219084),
    "x2": (-0.59062355294262692, 0.10757079641686802),
    "const": (0.86066776244291532, 0.20759434812884373),
    "rho": (0.43458685320812407, 0.17479464807951781),
    "lambda": (-0.63925270501669329, 0.26936228329475814),
}
M11 = {
    "x1": (0.67968457728853116, 0.11106130912453456),
    "x2": (-0.59384085099897321, 0.10357334409684112),
    "const": (0.87609440640969005, 0.22659624417058127),
    "rho": (0.4210567389925064, 0.18575228166519986),
    "lambda": (-0.6117747457588536, 0.28033631385466423),
}
M9 = {
    "x1": (0.70102627794378902, 0.11772420851844217),
    "x2": (-0.5784942287376551, 0.12470442842749509),
    "const": (1.6956636048639808, 0.45298132423872461),
    "W_x1": (0.66842948031992933, 0.43297381681662811),
    "W_x2": (-0.53569710725873598, 0.25299938614413708),
    "rho": (-0.26261022709924475, 0.36883960687308165),
    "lambda": (-0.12436831267065163, 0.47577936669373255),
}
GS = dict(rtol=5e-6, rtol_lambda=1e-5)


@pytest.mark.parametrize("robust, ref", [(None, M3), ("het", M4)])
def test_sem_gmm_gs2sls_matches_spregress(lat, robust, ref):
    df, W = lat
    res = sp.sem_gmm(W, df, F, row_normalize=False, method="gs2sls", robust=robust)
    _check(res, ref, **GS)


def test_sem_gmm_gs2sls_first_step_is_least_squares(lat):
    """Stata ``e(delta_2sls)`` and ``e(rho_2sls)`` of m3."""
    df, W = lat
    res = sp.sem_gmm(W, df, F, row_normalize=False, method="gs2sls")
    step1 = res.diagnostics["coef_2sls"]
    assert step1["x1"] == pytest.approx(0.705255764151383, rel=1e-12)
    assert step1["x2"] == pytest.approx(-0.572214655128679, rel=1e-12)
    assert step1["const"] == pytest.approx(1.37317041967362, rel=1e-12)
    assert res.diagnostics["lambda_2sls"] == pytest.approx(
        -0.2431661093365424, rel=1e-6
    )


@pytest.mark.parametrize(
    "kwargs, ref",
    [({}, M5), ({"robust": "het"}, M6), ({"w_lags": 1}, M11)],
)
def test_sarar_gmm_gs2sls_matches_spregress(lat, kwargs, ref):
    df, W = lat
    res = sp.sarar_gmm(W, df, F, row_normalize=False, method="gs2sls", **kwargs)
    _check(res, ref, **GS)
    V = res.model_info["vcov"]
    np.testing.assert_allclose(
        np.sqrt(np.diag(V)), res.std_errors.to_numpy(), rtol=1e-12
    )


def test_sarar_gmm_gs2sls_joint_covariance(lat):
    """Off-diagonal of Stata ``e(V)`` of m5 at default tolerances (the
    covariance of the two spatial parameters and of rho with the
    constant)."""
    df, W = lat
    res = sp.sarar_gmm(W, df, F, row_normalize=False, method="gs2sls")
    V = res.model_info["vcov"]
    assert V.loc["rho", "lambda"] == pytest.approx(-0.0220250365578482, rel=2e-5)
    assert V.loc["const", "rho"] == pytest.approx(-0.0402263897289654, rel=2e-5)


def test_sarar_gmm_gs2sls_with_lagged_covariates(lat):
    """``ivarlag(W: x1 x2)``: the lags are ordinary regressors, and the
    instrument lags that duplicate them are dropped."""
    df, W = lat
    d = df.assign(W_x1=W @ df.x1.to_numpy(), W_x2=W @ df.x2.to_numpy())
    res = sp.sarar_gmm(
        W,
        d,
        F + " + W_x1 + W_x2",
        row_normalize=False,
        method="gs2sls",
        robust="het",
    )
    _check(res, M9, **GS)


def test_sarar_gmm_default_method_unchanged(lat):
    """``method="kp"`` stays the Kelejian-Prucha estimator of R
    ``spatialreg::gstsls`` (1.4.3 on this lattice, ``mat2listw(W,
    style="M")``: Rho_Wy 0.567272674649, lambda -0.754333387373), with no
    standard error for lambda."""
    df, W = lat
    # the NaN standard error is announced, with the method that has one
    with pytest.warns(sp.exceptions.StatsPAIWarning, match="no standard error"):
        res = sp.sarar_gmm(W, df, F, row_normalize=False)
    assert res.params["rho"] == pytest.approx(0.567272674649, rel=1e-8)
    assert res.params["lambda"] == pytest.approx(-0.754333387373, rel=1e-6)
    assert np.isnan(res.std_errors["lambda"])


def test_gmm_method_and_option_validation(lat):
    df, W = lat
    with pytest.raises(MethodIncompatibility):
        sp.sem_gmm(W, df, F, method="ml")
    with pytest.raises(MethodIncompatibility):
        sp.sarar_gmm(W, df, F, method="efficient")
    with pytest.raises(MethodIncompatibility):
        sp.sarar_gmm(W, df, F, method="gs2sls", sig2n_k=True)


def test_sem_gmm_kp_lambda_standard_error_is_calibrated():
    """The analytic standard error of the unweighted-moments lambda equals
    the sampling standard deviation: 150 draws from a spatial-error DGP on
    an 8 x 8 lattice (lambda = 0.4). The Monte Carlo standard deviation has
    a relative error of about 1/sqrt(2 * 150) = 6%, and n = 64 leaves some
    finite-sample gap, hence the 20% band."""
    side = 8
    n = side * side
    r = np.repeat(np.arange(side), side)
    c = np.tile(np.arange(side), side)
    W = (
        (np.abs(r[:, None] - r[None, :]) + np.abs(c[:, None] - c[None, :])) == 1
    ).astype(float)
    W = W / W.sum(1, keepdims=True)
    rng = np.random.default_rng(26)
    x = rng.normal(size=n)
    A_inv = np.linalg.inv(np.eye(n) - 0.4 * W)
    lam, se = [], []
    for _ in range(150):
        df = pd.DataFrame({"y": 1.0 + 0.5 * x + A_inv @ rng.normal(size=n), "x": x})
        res = sp.sem_gmm(W, df, "y ~ x")
        lam.append(res.params["lambda"])
        se.append(res.std_errors["lambda"])
    assert np.all(np.isfinite(se))
    assert np.mean(se) == pytest.approx(np.std(lam, ddof=1), rel=0.20)


# --------------------------------------------------------------------- #
#  Maximum likelihood: observed-information variance
# --------------------------------------------------------------------- #

M7 = {
    "x1": (0.70296630231360968, 0.11827353972252198),
    "x2": (-0.57014814827830951, 0.11902434496501044),
    "const": (1.3408807176042647, 0.23404753135874656),
    "rho": (0.028332860016972664, 0.17616425334966473),
}
M8 = {
    "x1": (0.74166873955184898, 0.11630631932520613),
    "x2": (-0.61157654112290616, 0.11711377571062036),
    "const": (1.3687751726289488, 0.095147358362465045),
    "lambda": (-0.27625263317848575, 0.22891075320034177),
}


@pytest.mark.parametrize("fn, ref", [("sar", M7), ("sem", M8)])
def test_ml_oim_matches_spregress_ml(lat, fn, ref):
    df, W = lat
    res = getattr(sp, fn)(W, df, F, row_normalize=False, vce="oim")
    _check(res, ref, rtol=1e-6)


@pytest.mark.parametrize("fn", ["sar", "sem"])
def test_ml_vce_default_is_expected_information(lat, fn):
    df, W = lat
    a = getattr(sp, fn)(W, df, F, row_normalize=False)
    b = getattr(sp, fn)(W, df, F, row_normalize=False, vce="eim")
    np.testing.assert_array_equal(a.std_errors.to_numpy(), b.std_errors.to_numpy())
    with pytest.raises(MethodIncompatibility):
        getattr(sp, fn)(W, df, F, vce="robust")


def test_sem_oim_is_the_inverse_numerical_hessian(lat):
    """``vce="oim"`` against a finite-difference Hessian of the
    unconcentrated log-likelihood in (beta, lambda, sigma2)."""
    df, W = lat
    n = len(df)
    y = df.y.to_numpy()
    X = np.column_stack([np.ones(n), df.x1, df.x2])
    res = sp.sem(W, df, F, row_normalize=False, vce="oim")
    ev = np.linalg.eigvalsh(W)

    def loglik(t):
        beta, lam, s2 = t[:3], t[3], t[4]
        e = (y - X @ beta) - lam * (W @ (y - X @ beta))
        return (
            -0.5 * n * np.log(2 * np.pi * s2)
            + np.sum(np.log(1 - lam * ev))
            - e @ e / (2 * s2)
        )

    b = res.params[["const", "x1", "x2"]].to_numpy()
    lam = float(res.params["lambda"])
    u = y - X @ b
    e = u - lam * (W @ u)
    theta = np.concatenate([b, [lam, e @ e / n]])
    k = theta.size
    h = 1e-4 * np.maximum(1.0, np.abs(theta))
    H = np.empty((k, k))
    for i in range(k):
        for j in range(k):
            ei = np.zeros(k)
            ej = np.zeros(k)
            ei[i] = h[i]
            ej[j] = h[j]
            H[i, j] = (
                loglik(theta + ei + ej)
                - loglik(theta + ei - ej)
                - loglik(theta - ei + ej)
                + loglik(theta - ei - ej)
            ) / (4 * h[i] * h[j])
    V = np.linalg.inv(-H)[:4, :4]
    # central differences with a 1e-4 step: truncation error ~1e-7 relative
    np.testing.assert_allclose(res.model_info["vcov"].to_numpy(), V, rtol=1e-5)


# --------------------------------------------------------------------- #
#  Book data: homicide rates in the 159 counties of Georgia
# --------------------------------------------------------------------- #

_CACHE = Path.home() / ".cache" / "mus2-data"


@pytest.fixture(scope="module")
def georgia():
    data = _CACHE / "mus226georgia.dta"
    shape = _CACHE / "mus226georgia_shp.dta"
    if not (data.exists() and shape.exists()):
        pytest.skip("book data not in ~/.cache/mus2-data")
    d = pd.read_stata(data).sort_values("_ID").reset_index(drop=True)
    shp = pd.read_stata(shape).dropna(subset=["_X", "_Y"])
    corners: dict = {}
    for i, x, y in zip(shp["_ID"].astype(int), shp["_X"], shp["_Y"]):
        corners.setdefault((x, y), set()).add(i)
    pos = {int(v): k for k, v in enumerate(d["_ID"])}
    W = np.zeros((len(d), len(d)))
    for members in corners.values():
        for i in members:
            for j in members - {i}:
                W[pos[i], pos[j]] = 1.0
    # spmatrix create contiguity: spectral normalisation by default
    W /= np.max(np.abs(np.linalg.eigvalsh(W)))
    d = d[["hrate", "ln_population", "poverty"]].astype(float)
    return d, W


FG = "hrate ~ ln_population + poverty"


def test_book_sar_gs2sls_heteroskedastic(georgia):
    """``spregress hrate ln_population poverty, gs2sls dvarlag(W)
    heteroskedastic`` (section 26.6; through 1.47.0 rho was 0.022354)."""
    d, W = georgia
    res = sp.sar_gmm(W, d, FG, row_normalize=False, robust="het", w_lags=2)
    ref = {
        "ln_population": (1.5818353879439666, 0.64815730854366505),
        "poverty": (0.62267994184705344, 0.10878886913755874),
        "const": (-13.292081797895971, 7.4103592135183858),
        "rho": (0.037984174913317403, 0.11233028749122002),
    }
    _check(res, ref, rtol=1e-8)


def test_book_sem_gs2sls_heteroskedastic(georgia):
    """``spregress ..., gs2sls errorlag(W) heteroskedastic`` (section 26.7;
    through 1.47.0 lambda was 0.107314 with no standard error)."""
    d, W = georgia
    res = sp.sem_gmm(W, d, FG, row_normalize=False, robust="het", method="gs2sls")
    ref = {
        "ln_population": (1.5497402312647921, 0.63635410788459745),
        "poverty": (0.63882697027326785, 0.10388665122211102),
        "const": (-12.812661331546906, 7.419306448478066),
        "lambda": (0.11464652259806846, 0.1404569588307959),
    }
    _check(res, ref, **GS)


def test_book_sarar_durbin_gs2sls_heteroskedastic(georgia):
    """``spregress ..., gs2sls dvarlag(W) errorlag(W) ivarlag(W:
    ln_population poverty) heteroskedastic`` (section 26.8; through 1.47.0
    rho was 0.160 and lambda -0.019)."""
    d, W = georgia
    d = d.assign(
        W_ln_population=W @ d.ln_population.to_numpy(),
        W_poverty=W @ d.poverty.to_numpy(),
    )
    res = sp.sarar_gmm(
        W,
        d,
        FG + " + W_ln_population + W_poverty",
        row_normalize=False,
        robust="het",
        method="gs2sls",
    )
    ref = {
        "ln_population": (1.2443900089890576, 0.59982895319037188),
        "poverty": (0.70423931355910163, 0.1343533213670815),
        "const": (-11.684416229793896, 7.016308186474709),
        "W_ln_population": (0.0059698215914067987, 0.36376601731077496),
        "W_poverty": (-0.42111374919468858, 0.24917274349294866),
        "rho": (0.59429672800160915, 0.42831093471068038),
        "lambda": (-0.39408468207146091, 0.38109690839460053),
    }
    _check(res, ref, **GS)


def test_book_ml_oim(georgia):
    """``spregress ..., ml dvarlag(W)`` and ``ml errorlag(W)`` (sections
    26.6 and 26.7). Stata's ML coefficients are converged to about 1e-8,
    which moves its standard errors by up to 6e-7 relative; hence 2e-6."""
    d, W = georgia
    sar = sp.sar(W, d, FG, row_normalize=False, vce="oim")
    _check(
        sar,
        {
            "ln_population": (1.5582823401120156, 0.52801272359016838),
            "poverty": (0.61385299523401338, 0.097182475928614065),
            "const": (-13.229322721322514, 6.0817950738732209),
            "rho": (0.065229357359285117, 0.095840911063809556),
        },
        rtol=2e-6,
    )
    sem = sp.sem(W, d, FG, row_normalize=False, vce="oim")
    _check(
        sem,
        {
            "ln_population": (1.5478024853017196, 0.5344944924046322),
            "poverty": (0.63896771003590569, 0.095153308110948298),
            "const": (-12.796177885542061, 6.1590949115488067),
            "lambda": (0.11163104962190626, 0.14418666955979725),
        },
        rtol=2e-6,
    )
