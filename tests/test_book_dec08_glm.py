"""sp.glm fixes from the December 2026 textbook problem reports.

Reports: Bivand (offset null deviance), Cameron-Trivedi count data (HAC
lags), Hardin-Hilbe GLM (inverse-Gaussian link, NB maximum, Gaussian
log-likelihood, log-log link, fixed NB alpha and canonical NB link), Jones
applied health economics (gamma with a square-root link), Gould ML in Stata
(OPG variance).

Every reference number comes from the simulated data below, written to CSV
with ``float_format="%.17g"`` and read by Stata 18 / R 4.5 with the command
quoted next to it. Stata runs used ``ltol(1e-14) tolerance(1e-12)
nrtolerance(1e-12)`` where marked "tight"; Stata's default ML tolerance
leaves non-canonical fits ~1e-6 short of the maximum.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility


def _counts(n=300, seed=20261208):
    rng = np.random.default_rng(seed)
    x1 = np.round(rng.normal(size=n), 4)
    x2 = np.round(rng.uniform(size=n), 4)
    lnexp = np.round(rng.uniform(-1, 2, size=n), 4)
    mu = np.exp(-0.5 + 0.4 * x1 - 0.6 * x2 + lnexp)
    y = rng.poisson(mu)
    lam = rng.gamma(2.0, mu / 2.0)
    ynb = rng.poisson(lam)
    return pd.DataFrame({"y": y, "ynb": ynb, "x1": x1, "x2": x2, "lnexp": lnexp})


def _positive(n=250, seed=7):
    rng = np.random.default_rng(seed)
    x1 = np.round(rng.uniform(size=n), 4)
    x2 = np.round(rng.uniform(size=n), 4)
    mu = 1.0 / np.sqrt(0.5 + 1.0 * x1 + 0.5 * x2)
    yig = rng.wald(mu, 4.0)
    ygam = rng.gamma(3.0, (2.0 + 3.0 * x1 + x2) ** 2 / 3.0)
    yg = 1.0 + 2.0 * x1 - x2 + rng.normal(scale=0.7, size=n)
    w = rng.integers(1, 4, size=n)
    return pd.DataFrame(
        {
            "yig": np.round(yig, 6),
            "ygam": np.round(ygam, 4),
            "yg": np.round(yg, 4),
            "x1": x1,
            "x2": x2,
            "w": w,
        }
    )


def _binary(n=400, seed=11):
    rng = np.random.default_rng(seed)
    x1 = np.round(rng.normal(size=n), 4)
    x2 = rng.integers(0, 2, size=n)
    p = np.exp(-np.exp(-(0.3 + 0.8 * x1 - 0.5 * x2)))
    y = (rng.uniform(size=n) < p).astype(int)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


def _skewed_costs(seed):
    rng = np.random.default_rng(seed)
    n = 200
    x1 = rng.integers(0, 2, n)
    x2 = rng.integers(0, 2, n)
    x3 = np.round(rng.uniform(0, 5, n), 3)
    m = (20 + 15 * x1 + 25 * x2 + 6 * x3) ** 2
    y = np.round(rng.gamma(0.6, m / 0.6), 2) + 1
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})


@pytest.fixture(scope="module")
def counts():
    return _counts()


@pytest.fixture(scope="module")
def positive():
    return _positive()


@pytest.fixture(scope="module")
def binary():
    return _binary()


def _vals(res, names=("Intercept", "x1", "x2")):
    return np.array([res[k] for k in names])


# ---------------------------------------------------------------------------
# Bivand #1: the null model keeps the offset
# ---------------------------------------------------------------------------


def test_poisson_offset_null_deviance_matches_r(counts):
    # R: glm(y ~ x1 + x2 + offset(lnexp), poisson)$null.deviance;
    #    logLik(glm(y ~ 1 + offset(lnexp), poisson))
    g = sp.glm("y ~ x1 + x2", data=counts, family="poisson", offset="lnexp")
    assert g.diagnostics["Null deviance"] == pytest.approx(359.742193852141, rel=1e-10)
    assert g.diagnostics["Log-Likelihood (null)"] == pytest.approx(
        -369.292364955556, rel=1e-10
    )
    # Stata: glm y x1 x2, family(poisson) offset(lnexp) -> e(ll)
    assert g.diagnostics["Log-Likelihood"] == pytest.approx(
        -330.741161305481, rel=1e-10
    )


def test_null_without_offset_is_the_mean_model(counts):
    # R: glm(y ~ x1 + x2, poisson)$null.deviance
    g = sp.glm("y ~ x1 + x2", data=counts, family="poisson")
    assert g.diagnostics["Null deviance"] == pytest.approx(545.392181030103, rel=1e-10)


def test_nb_and_gamma_offset_null_match_r(counts, positive):
    # R (MASS): glm(ynb ~ x1 + x2 + offset(lnexp), negative.binomial(theta = 2))
    g = sp.glm(
        "ynb ~ x1 + x2",
        data=counts,
        family="negative_binomial",
        offset="lnexp",
        nb_alpha=0.5,
    )
    assert g.diagnostics["Null deviance"] == pytest.approx(323.477799496398, rel=1e-9)
    assert g.diagnostics["Log-Likelihood (null)"] == pytest.approx(
        -399.04130997696, rel=1e-9
    )
    # R: glm(ygam ~ x1 + x2 + offset(log(x1 + 1)), Gamma(link = "log"));
    #    logLik of the intercept + offset model
    d = positive.assign(lo=np.log(positive["x1"] + 1))
    g = sp.glm("ygam ~ x1 + x2", data=d, family="gamma", link="log", offset="lo")
    assert g.diagnostics["Null deviance"] == pytest.approx(118.922952691533, rel=1e-9)
    assert g.diagnostics["Log-Likelihood (null)"] == pytest.approx(
        -888.802553442775, rel=1e-9
    )
    assert g.diagnostics["Log-Likelihood"] == pytest.approx(-870.093592237305, rel=1e-9)


# ---------------------------------------------------------------------------
# Cameron-Trivedi D1: HAC lags
# ---------------------------------------------------------------------------


def test_hac_lags_match_stata(counts, positive, binary):
    # Stata: tsset t (row order); glm y x1 x2, family(poisson) vce(hac nwest 4)
    g = sp.glm("y ~ x1 + x2", data=counts, family="poisson", robust="hac", lags=4)
    stata = [0.135568002407546, 0.0936223399341268, 0.245642122315643]
    np.testing.assert_allclose(_vals(g.std_errors), stata, rtol=1e-7)
    assert g.model_info["hac_lags"] == 4
    # the Stata spelling gives the same numbers
    g2 = sp.glm("y ~ x1 + x2", data=counts, family="poisson", vce="hac nwest 4")
    np.testing.assert_allclose(g2.std_errors.values, g.std_errors.values, rtol=1e-14)
    # Stata: glm yg x1 x2, family(gaussian) vce(hac nwest 2)
    g = sp.glm("yg ~ x1 + x2", data=positive, robust="hac", lags=2)
    stata = [0.114851167704946, 0.154249615232035, 0.164685271925383]
    np.testing.assert_allclose(_vals(g.std_errors), stata, rtol=1e-7)
    # Stata: glm y x1 x2, family(binomial) link(loglog) vce(hac nwest 3)
    # (non-canonical: observed-information bread)
    g = sp.glm(
        "y ~ x1 + x2", data=binary, family="binomial", link="loglog", vce="hac", lags=3
    )
    stata = [0.116949308084558, 0.0869164259605203, 0.16156928847448]
    np.testing.assert_allclose(_vals(g.std_errors), stata, rtol=1e-6)


def test_hac_zero_lags_is_hc0(counts):
    # Newey-West with no lags is the HC0 sandwich (identity of the formula)
    a = sp.glm("y ~ x1 + x2", data=counts, family="poisson", robust="hac", lags=0)
    b = sp.glm("y ~ x1 + x2", data=counts, family="poisson", robust="hc0")
    np.testing.assert_allclose(a.std_errors.values, b.std_errors.values, rtol=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"robust": "robust", "lags": 2},
        {"robust": "hac", "lags": -1},
        {"robust": "hac", "lags": 1.5},
        {"robust": "hac gallant 3"},
        {"robust": "hac nwest 3", "lags": 2},
    ],
)
def test_hac_lags_refusals(counts, kwargs):
    with pytest.raises(MethodIncompatibility):
        sp.glm("y ~ x1 + x2", data=counts, family="poisson", **kwargs)


# ---------------------------------------------------------------------------
# Hardin-Hilbe A1: inverse-Gaussian canonical link, power(p) links
# ---------------------------------------------------------------------------


def test_inverse_gaussian_default_link_is_inverse_squared(positive):
    # R: glm(yig ~ x1 + x2, family = inverse.gaussian())  (link 1/mu^2)
    g = sp.glm("yig ~ x1 + x2", data=positive, family="inverse_gaussian")
    assert g.model_info["link"] == "power(-2)"
    r_coef = [0.466671549575271, 0.762166283843438, 0.69275669613796]
    np.testing.assert_allclose(_vals(g.params), r_coef, rtol=1e-8)
    r_se = [0.145548609328473, 0.230999918487805, 0.241931016265256]
    np.testing.assert_allclose(_vals(g.std_errors), r_se, rtol=1e-6)
    # R logLik
    assert g.diagnostics["Log-Likelihood"] == pytest.approx(-110.07964807174, rel=1e-9)
    # Stata: glm yig x1 x2, family(igaussian) gives x1 .762166391613722 (ML
    # stopping rule); the spellings of the same link agree to the last digit
    for spelling in ("power(-2)", "power -2", "1/mu^2"):
        h = sp.glm(
            "yig ~ x1 + x2", data=positive, family="inverse_gaussian", link=spelling
        )
        np.testing.assert_allclose(h.params.values, g.params.values, rtol=1e-12)


def test_power_half_link_is_the_sqrt_link(positive):
    a = sp.glm("ygam ~ x1 + x2", data=positive, family="gamma", link="power(0.5)")
    b = sp.glm("ygam ~ x1 + x2", data=positive, family="gamma", link="sqrt")
    np.testing.assert_allclose(a.params.values, b.params.values, rtol=1e-9)


def test_power_link_spelling_refused(positive):
    with pytest.raises(MethodIncompatibility):
        sp.glm("ygam ~ x1", data=positive, family="gamma", link="power(abc)")


# ---------------------------------------------------------------------------
# Hardin-Hilbe A3 / C2: NB at its maximum; fixed alpha; canonical NB link
# ---------------------------------------------------------------------------


def test_nb_ml_matches_stata_nbinomial_ml(counts):
    # Stata (tight): glm ynb x1 x2, family(nbinomial ml); same b as nbreg
    g = sp.glm("ynb ~ x1 + x2", data=counts, family="negative_binomial")
    stata_b = [0.233685266402886, 0.325706166529668, -0.463083221761884]
    np.testing.assert_allclose(_vals(g.params), stata_b, rtol=1e-8)
    assert g.diagnostics["NB alpha"] == pytest.approx(1.148972560546352, rel=1e-8)
    assert g.diagnostics["Log-Likelihood"] == pytest.approx(
        -423.230255187028, rel=1e-11
    )
    # OIM standard errors at the fixed ML alpha
    stata_se = [0.158169283947377, 0.0860307530719268, 0.295361525203579]
    np.testing.assert_allclose(_vals(g.std_errors), stata_se, rtol=1e-7)
    assert g.model_info["nb_alpha_fixed"] is False


def test_nb_fixed_alpha_matches_stata(counts):
    # Stata (tight): glm ynb x1 x2, family(nbinomial 0.5)
    g = sp.glm("ynb ~ x1 + x2", data=counts, family="negative_binomial", nb_alpha=0.5)
    assert g.diagnostics["NB alpha"] == 0.5
    assert g.model_info["nb_alpha_fixed"] is True
    stata_b = [0.223458896860713, 0.330377261404234, -0.442323727840034]
    np.testing.assert_allclose(_vals(g.params), stata_b, rtol=1e-8)
    stata_se = [0.130734981123991, 0.0719093801949338, 0.246115382293837]
    np.testing.assert_allclose(_vals(g.std_errors), stata_se, rtol=1e-7)
    assert g.diagnostics["Log-Likelihood"] == pytest.approx(
        -430.520476158226, rel=1e-11
    )
    assert g.diagnostics["Deviance"] == pytest.approx(386.436131858922, rel=1e-10)


def test_nb_canonical_link_matches_stata(counts):
    # Stata (tight): glm ynb x1 x2, family(nbinomial 0.5) link(nbinomial)
    g = sp.glm(
        "ynb ~ x1 + x2",
        data=counts,
        family="negative_binomial",
        nb_alpha=0.5,
        link="nbinomial",
    )
    stata_b = [-0.980656210651438, 0.212462656304952, -0.254666792586973]
    np.testing.assert_allclose(_vals(g.params), stata_b, rtol=1e-8)
    stata_se = [0.0824400704156341, 0.0439680477204018, 0.157093231676128]
    np.testing.assert_allclose(_vals(g.std_errors), stata_se, rtol=1e-6)
    assert g.diagnostics["Log-Likelihood"] == pytest.approx(
        -430.394022057105, rel=1e-10
    )
    # canonical link: observed and expected information coincide
    e = sp.glm(
        "ynb ~ x1 + x2",
        data=counts,
        family="negative_binomial",
        nb_alpha=0.5,
        link="nbinomial",
        information="expected",
    )
    np.testing.assert_allclose(e.std_errors.values, g.std_errors.values, rtol=1e-6)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"family": "poisson", "nb_alpha": 0.5},
        {"family": "negative_binomial", "nb_alpha": 0.0},
        {"family": "negative_binomial", "nb_alpha": -1.0},
        {"family": "negative_binomial", "link": "nbinomial"},
    ],
)
def test_nb_alpha_refusals(counts, kwargs):
    with pytest.raises(MethodIncompatibility):
        sp.glm("ynb ~ x1 + x2", data=counts, **kwargs)


# ---------------------------------------------------------------------------
# Hardin-Hilbe B1: log-likelihood at R's dispersion
# ---------------------------------------------------------------------------


def test_log_likelihood_at_r_dispersion(positive):
    # R logLik(glm(yg ~ x1 + x2)); Stata glm yg x1 x2 e(ll) is the same
    g = sp.glm("yg ~ x1 + x2", data=positive)
    assert g.diagnostics["Log-Likelihood"] == pytest.approx(
        -264.969196527516, rel=1e-12
    )
    # closed form: -n/2 (log(2 pi dev / n) + 1)
    n, dev = len(positive), g.diagnostics["Deviance"]
    assert g.diagnostics["Log-Likelihood"] == pytest.approx(
        -0.5 * n * (np.log(2 * np.pi * dev / n) + 1), rel=1e-12
    )
    # R logLik(glm(yg ~ x1 + x2, weights = w)), prior weights
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = sp.glm("yg ~ x1 + x2", data=positive, weights="w")
    assert g.diagnostics["Log-Likelihood"] == pytest.approx(
        -284.174561161895, rel=1e-12
    )
    # R logLik for Gamma(link = "log") and inverse.gaussian(link = "log")
    g = sp.glm("ygam ~ x1 + x2", data=positive, family="gamma", link="log")
    assert g.diagnostics["Log-Likelihood"] == pytest.approx(
        -870.020885510171, rel=1e-10
    )
    g = sp.glm("yig ~ x1 + x2", data=positive, family="inverse_gaussian", link="log")
    assert g.diagnostics["Log-Likelihood"] == pytest.approx(-110.768299888389, rel=1e-9)


# ---------------------------------------------------------------------------
# Hardin-Hilbe C1: log-log link
# ---------------------------------------------------------------------------


def test_loglog_link_matches_stata(binary):
    # Stata: glm y x1 x2, family(binomial) link(loglog)
    g = sp.glm("y ~ x1 + x2", data=binary, family="binomial", link="loglog")
    stata_b = [0.481353003327645, 0.871413363366152, -0.647122027544932]
    np.testing.assert_allclose(_vals(g.params), stata_b, rtol=1e-6)
    stata_se = [0.113749411834476, 0.0992289409300455, 0.15180139271311]
    np.testing.assert_allclose(_vals(g.std_errors), stata_se, rtol=1e-6)
    assert g.diagnostics["Log-Likelihood"] == pytest.approx(
        -216.507839708899, rel=1e-10
    )


def test_loglog_is_cloglog_of_the_complement(binary):
    # P(y=1) = exp(-exp(-eta)) = 1 - P(1-y = 1) under cloglog with index -eta
    a = sp.glm("y ~ x1 + x2", data=binary, family="binomial", link="loglog")
    b = sp.glm(
        "z ~ x1 + x2",
        data=binary.assign(z=1 - binary["y"]),
        family="binomial",
        link="cloglog",
    )
    np.testing.assert_allclose(a.params.values, -b.params.values, rtol=1e-7)


# ---------------------------------------------------------------------------
# Jones A1: gamma with a square-root link (step halving)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "seed, stata",
    [
        # Stata (tight): glm y x1 x2 x3, family(gamma) link(power 0.5)
        (0, [15.8155751276738, 13.4043658502478, 28.9123660140851, 5.90016458917122]),
        # here R glm stops ("no valid set of coefficients"): the first IRLS
        # step leaves the domain and is halved towards the constant model
        (6, [18.2468308929178, 14.119245254709, 31.9182717286273, 5.7750215744285]),
    ],
)
def test_gamma_sqrt_link_converges_to_stata(seed, stata):
    d = _skewed_costs(seed)
    g = sp.glm("y ~ x1 + x2 + x3", data=d, family="gamma", link="sqrt")
    assert g.model_info["converged"]
    np.testing.assert_allclose(
        _vals(g.params, ("Intercept", "x1", "x2", "x3")), stata, rtol=1e-8
    )


def test_gamma_sqrt_simple_matches_stata(positive):
    # Stata (tight): glm ygam x1 x2, family(gamma) link(power 0.5)
    g = sp.glm("ygam ~ x1 + x2", data=positive, family="gamma", link="sqrt")
    stata = [2.20221017523995, 2.68949385775467, 0.651494301376254]
    np.testing.assert_allclose(_vals(g.params), stata, rtol=1e-8)


# ---------------------------------------------------------------------------
# Gould C4: vce(opg)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "data_name, formula, family, link, stata",
    [
        # Stata: glm y x1 x2, family(poisson) vce(opg)
        (
            "counts",
            "y ~ x1 + x2",
            "poisson",
            None,
            [0.0814931869966174, 0.0364492150036212, 0.161911087831652],
        ),
        # Stata: glm y x1 x2, family(binomial) vce(opg)
        (
            "binary",
            "y ~ x1 + x2",
            "binomial",
            None,
            [0.167390875171051, 0.176337409956359, 0.237943024338933],
        ),
        # Stata: glm y x1 x2, family(binomial) link(loglog) vce(opg)
        (
            "binary",
            "y ~ x1 + x2",
            "binomial",
            "loglog",
            [0.118667180969415, 0.110724936330874, 0.151917801223911],
        ),
        # Stata: glm yg x1 x2, family(gaussian) vce(opg)
        (
            "positive",
            "yg ~ x1 + x2",
            "gaussian",
            None,
            [0.119954654377655, 0.149197909310918, 0.161466894151458],
        ),
        # Stata (tight): glm ygam x1 x2, family(gamma) link(log) vce(opg)
        (
            "positive",
            "ygam ~ x1 + x2",
            "gamma",
            "log",
            [0.120941319864813, 0.13597823516352, 0.13891224466514],
        ),
    ],
)
def test_opg_matches_stata_glm(request, data_name, formula, family, link, stata):
    d = request.getfixturevalue(data_name)
    g = sp.glm(formula, data=d, family=family, link=link, vce="opg")
    assert g.model_info["robust"] == "opg"
    np.testing.assert_allclose(_vals(g.std_errors), stata, rtol=1e-6)


def test_opg_refusals(counts):
    with pytest.raises(MethodIncompatibility):
        sp.glm("y ~ x1", data=counts, family="poisson", vce="opg", cluster="x2")
    with pytest.raises(MethodIncompatibility):
        sp.glm("y ~ x1", data=counts, family="poisson", vce="opg", weights="x2")
    with pytest.raises(MethodIncompatibility):
        sp.glm("y ~ x1", data=counts, family="poisson", vce="opg", lags=2)


# ---------------------------------------------------------------------------
# Null model of a GLM without a constant: linkinv(offset), as R glm
# ---------------------------------------------------------------------------

_NOCONS = (
    __import__("pathlib").Path(__file__).parent
    / "fixtures"
    / "book_dec08_glm"
    / "glm_nocons.csv"
)


@pytest.mark.parametrize(
    "formula, family, null_dev, dev",
    [
        # tests/fixtures/book_dec08_glm/glm_nocons.R (R 4.5.2)
        ("cnt ~ 0 + x", "poisson", 88.3312452850868, 54.5987238284036),
        ("b ~ 0 + x", "binomial", 83.1776616671934, 75.4316376288668),
        ("g ~ 0 + x + z", "gaussian", 122.433, 59.1663831293984),
        ("cnt ~ 1 + x", "poisson", 65.1345024520167, 43.135948627704),
    ],
)
def test_null_deviance_without_constant_matches_r(formula, family, null_dev, dev):
    d = pd.read_csv(_NOCONS)
    r = sp.glm(formula, data=d, family=family)
    assert r.diagnostics["Null deviance"] == pytest.approx(null_dev, rel=1e-10)
    assert r.diagnostics["Deviance"] == pytest.approx(dev, rel=1e-10)


def test_null_model_without_constant_undefined_for_inverse_link_warns():
    d = pd.read_csv(_NOCONS)
    d["pos"] = np.exp(0.2 * d["x"]) + 1.0
    with pytest.warns(UserWarning, match="linkinv"):
        r = sp.glm("pos ~ 0 + z", data=d, family="gamma")
    assert np.isnan(r.diagnostics["Null deviance"])
