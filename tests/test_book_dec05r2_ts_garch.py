"""Round-2 textbook items on the GARCH family and nonlinear time series.

Items: becketti-time-series-stata:C1 (ARMA mean in ``sp.garch``),
tsay-financial-data-r:C3 (IGARCH / RiskMetrics, APARCH, NGARCH, fixed
parameters, skewed t), shumway-stoffer-time-series:C8 (APARCH, threshold
AR, Keenan / Tsay tests), colonescu-poe-with-r:C8 (Zakoian TGARCH,
APARCH-M, Phillips-Ouliaris), tsay-financial-data-r:C5 (ACD).

Every series is simulated here with a fixed seed (the reference runs read
the same draws written with ``%.17g``). Reference values come from
Stata 18 MP ``arch``, R rugarch 1.5 / fGarch, R TSA, tsDyn and NTS, and
Ruey Tsay's own R programs (``igarch.r``, ``rmfit.r``, ``acd.r``), each
run as a black box; the command is given next to each number.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility
from statspai.timeseries import _garch_dists as gd
from statspai.timeseries import _garch_ext as gx

# ---------------------------------------------------------------- data


def sim(seed=20261205, T=800):
    """ARMA(1,1) mean, GJR variance, Student t(7) shocks."""
    rng = np.random.default_rng(seed)
    z = rng.standard_t(7, size=T + 100) * np.sqrt(5 / 7)
    eps = np.zeros(T + 100)
    s2 = np.full(T + 100, 1.0)
    u = np.zeros(T + 100)
    for t in range(1, T + 100):
        s2[t] = (
            0.05 + (0.05 + 0.10 * (eps[t - 1] < 0)) * eps[t - 1] ** 2 + 0.85 * s2[t - 1]
        )
        eps[t] = np.sqrt(s2[t]) * z[t]
        u[t] = 0.5 * u[t - 1] + eps[t] - 0.3 * eps[t - 1]
    return 0.1 + u[100:]


def sim3(seed=11, T=1500, d=1.2):
    """APARCH(1,1) with power 1.2 and normal shocks."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(T + 200)
    eps = np.zeros(T + 200)
    sd = np.full(T + 200, 1.0)
    for t in range(1, T + 200):
        sd[t] = (
            0.04
            + 0.10 * (abs(eps[t - 1]) - 0.5 * eps[t - 1]) ** d
            + 0.85 * sd[t - 1] ** d
        ) ** (1 / d)
        eps[t] = sd[t] * z[t]
    return 0.05 + eps[200:]


def sim4(seed=4, T=1500, nu=6.0, xi=0.8):
    """GARCH(1,1) with Fernandez-Steel skewed t shocks."""
    rng = np.random.default_rng(seed)
    c = np.sqrt((nu - 2) / nu)
    a = np.abs(rng.standard_t(nu, size=T + 200)) * c
    right = rng.uniform(size=T + 200) < xi**2 / (1 + xi**2)
    x = np.where(right, a * xi, -a / xi)
    x = (x - x.mean()) / x.std()
    eps = np.zeros(T + 200)
    s2 = np.ones(T + 200)
    for t in range(1, T + 200):
        s2[t] = 0.05 + 0.1 * eps[t - 1] ** 2 + 0.85 * s2[t - 1]
        eps[t] = np.sqrt(s2[t]) * x[t]
    return 0.02 + eps[200:]


@pytest.fixture(scope="module")
def y1():
    return sim()


@pytest.fixture(scope="module")
def y3():
    return sim3()


@pytest.fixture(scope="module")
def y4():
    return sim4()


def _close_to_ref(res, names, coef, se, coef_rtol_se=0.02, se_rtol=5e-3):
    """Estimates within 2% of a standard error of the reference (the two
    optimisers stop at different points of a flat optimum) and standard
    errors within ``se_rtol`` (numerical derivatives on both sides)."""
    p = res.params[names].to_numpy(float)
    s = res.std_errors[names].to_numpy(float)
    assert np.all(np.abs(p - np.asarray(coef)) <= coef_rtol_se * np.asarray(se)), (
        p,
        coef,
    )
    np.testing.assert_allclose(s, se, rtol=se_rtol)


# ------------------------------------------- becketti C1: ARMA mean


class TestArmaMean:
    # Stata 18: arch y, ar(1) ma(1) arch(1) garch(1)   (OPG standard errors)
    STATA_LL = -1106.314457607153
    STATA_B = [
        0.193363274471296,  # y:_cons
        0.474267634377904,  # ARMA:L.ar
        -0.256556892531001,  # ARMA:L.ma
        0.0447132793209344,  # ARCH:_cons
        0.115591744745728,  # ARCH:L.arch
        0.844665334648651,  # ARCH:L.garch
    ]
    STATA_SE = [
        0.0455696345454477,
        0.133093983929398,
        0.150955160615392,
        0.0175748574682923,
        0.0232597853921981,
        0.0339076979364171,
    ]
    NAMES = ["mu", "ar[1]", "ma[1]", "omega", "alpha[1]", "beta[1]"]

    def test_likelihood_at_stata_estimates_is_statas(self, y1):
        lay = gx.Layout(True, 0, 1, (1,), "garch", 1, 0, 1, "normal")
        ll = gx.filter_ext(np.array(self.STATA_B), y1, lay, "stata", False)[3].sum()
        # the same objective: equal to rounding
        assert abs(ll - self.STATA_LL) < 1e-9

    def test_arma_garch_matches_stata(self, y1):
        res = sp.garch(y1, ar=1, ma=1, vce="opg")
        assert res.param_names == self.NAMES
        # our optimum is at least as high as Stata's (it stops earlier)
        assert res.log_likelihood >= self.STATA_LL - 1e-9
        assert abs(res.log_likelihood - self.STATA_LL) < 1e-6
        _close_to_ref(res, self.NAMES, self.STATA_B, self.STATA_SE, se_rtol=2e-3)
        assert res.diagnostics["estimation_path"] == "extended"
        assert res.summary().startswith("ARMA(1,1)-GARCH(1,1)")

    def test_ma_lag_list_arch1(self, y1):
        # Stata 18: arch y, ma(1 2) arch(1)
        res = sp.garch(y1, p=0, q=1, ma=[1, 2], vce="opg")
        b = [0.1856272242165621, 0.2090175260002644, 0.1246179428448593,
             0.7644920196787781, 0.3115334265100658]  # fmt: skip
        se = [0.04449551116963747, 0.04484246159765768, 0.02884800423860578,
              0.04432784747212812, 0.05175888818739964]  # fmt: skip
        names = ["mu", "ma[1]", "ma[2]", "omega", "alpha[1]"]
        assert abs(res.log_likelihood - (-1137.557191541918)) < 1e-6
        _close_to_ref(res, names, b, se, se_rtol=2e-3)

    def test_arma_egarch_and_gjr(self, y1):
        # Stata 18: arch y, ar(1) ma(1) earch(1) egarch(1)
        eg = sp.garch(y1, ar=1, ma=1, model="egarch", vce="opg")
        assert abs(eg.log_likelihood - (-1095.845743959883)) < 1e-6
        assert abs(eg.params["theta[1]"] - (-0.1076223202396285)) < 1e-4
        assert abs(eg.params["gamma[1]"] - 0.2003604681770989) < 1e-4
        # Stata 18: arch y, ar(1) ma(1) arch(1) tarch(1) garch(1); its
        # threshold is on positive shocks: alpha = arch + tarch, gamma = -tarch
        gjr = sp.garch(y1, ar=1, ma=1, model="gjr", vce="opg")
        assert abs(gjr.log_likelihood - (-1098.099110519199)) < 1e-6
        alpha = 0.17659581734523 - 0.1407739578460699
        assert abs(gjr.params["alpha[1]"] - alpha) < 1e-4
        assert abs(gjr.params["gamma[1]"] - 0.1407739578460699) < 1e-4

    def test_forecast_mean_uses_ma_term(self, y1):
        res = sp.garch(y1, ar=1, ma=1, vce="opg")
        rho = res.params["ar[1]"]
        theta = res.params["ma[1]"]
        u_last = res.disturbances[-1]
        e_last = res.residuals[-1]
        f = res.forecast_mean(2)
        # one step: mu + rho u_T + theta eps_T;
        # two steps: mu + rho^2 u_T + rho theta eps_T
        assert abs(f[0] - (res.mu + rho * u_last + theta * e_last)) < 1e-12
        assert abs(f[1] - (res.mu + rho * (rho * u_last + theta * e_last))) < 1e-12

    def test_ma_argument_errors(self, y1):
        with pytest.raises(MethodIncompatibility, match="distinct positive lags"):
            sp.garch(y1, ma=[1, 1])
        with pytest.raises(MethodIncompatibility, match="non-negative lag count"):
            sp.garch(y1, ma=-1)


# ---------------------------------- tsay C3: IGARCH, fixed, APARCH, ...


class TestIntegratedAndFixed:
    def test_igarch_matches_stata_constraint(self, y3):
        # Stata 18: constraint 1 [ARCH]L.arch + [ARCH]L.garch = 1
        #           arch y, arch(1) garch(1) constraints(1) vce(oim)
        res = sp.garch(y3, model="igarch")
        names = ["mu", "omega", "alpha[1]", "beta[1]"]
        b = [
            0.06473870845852049,
            0.0104484915383768,
            0.148632116349001,
            0.851367883650999,
        ]
        se = [0.01541374416746369, 0.003180906813153656, 0.02210455277207935,
              0.02210455277207935]  # fmt: skip
        assert res.log_likelihood >= -1498.994629973358 - 1e-9
        assert abs(res.log_likelihood - (-1498.994629973358)) < 1e-5
        _close_to_ref(res, names, b, se, coef_rtol_se=0.01, se_rtol=1e-3)
        assert abs(res.persistence - 1.0) < 1e-12
        # vce(opg): .01500609957485121 .002834424626381812 .01967874700006127
        opg = sp.garch(y3, model="igarch", vce="opg")
        np.testing.assert_allclose(
            opg.std_errors[["mu", "omega", "alpha[1]"]],
            [0.01500609957485121, 0.002834424626381812, 0.01967874700006127],
            rtol=1e-3,
        )

    def test_igarch_matches_tsay_igarch(self, y3):
        # Tsay igarch.r: Igarch(y, include.mean=F, volcnt=T)
        #   estimates omega 0.01019869456318775, beta 0.85623844475467736,
        #   -loglik 1507.74032442982, s.e. 0.00313003 0.02164926
        res = sp.garch(y3, model="igarch", mean=False)
        assert abs(res.log_likelihood - (-1507.74032442982)) < 1e-6
        assert abs(res.params["omega"] - 0.01019869456318775) < 1e-5
        assert abs(res.params["beta[1]"] - 0.85623844475467736) < 1e-5
        np.testing.assert_allclose(
            res.std_errors[["omega", "beta[1]"]], [0.00313003, 0.02164926], rtol=2e-5
        )

    def test_riskmetrics_matches_tsay_rmfit(self, y3):
        # Tsay rmfit.r: RMfit(y) -> alpha 0.9099778081935685 (s.e. 0.0113652),
        # Vpred 0.7347632605962011, VaR / ES at 0.95: 1.208578014142351 /
        # 1.515605588117702, at 0.99: 1.709314949211289 / 1.958301490728646
        rm = sp.garch(y3, model="igarch", mean=False, fixed={"omega": 0.0})
        assert abs(rm.params["beta[1]"] - 0.9099778081935685) < 1e-6
        assert abs(rm.std_errors["alpha[1]"] - 0.0113652) < 1e-6
        assert np.isnan(rm.std_errors["omega"])
        assert abs(np.sqrt(rm.forecast(1)[0]) - 0.7347632605962011) < 1e-6
        for a, var, es in [
            (0.95, 1.208578014142351, 1.515605588117702),
            (0.99, 1.709314949211289, 1.958301490728646),
        ]:
            assert abs(rm.value_at_risk(a) - var) < 1e-6
            assert abs(rm.expected_shortfall(a) - es) < 1e-6

    def test_fixed_parameter_matches_stata_constraint(self, y3):
        # Stata 18: constraint 2 [ARCH]_cons = 0.03
        #           arch y, arch(1) garch(1) constraints(2) vce(oim)
        res = sp.garch(y3, fixed={"omega": 0.03})
        names = ["mu", "alpha[1]", "beta[1]"]
        b = [0.06412775719076041, 0.1276676944882243, 0.8098057367208378]
        se = [0.01559924847225022, 0.01917607072122104, 0.01646224193462307]
        assert abs(res.log_likelihood - (-1490.289792347906)) < 1e-6
        _close_to_ref(res, names, b, se, se_rtol=1e-3)
        assert res.params["omega"] == 0.03
        assert np.all(res.vcov.loc["omega"].to_numpy() == 0.0)
        # three free parameters in the information criteria
        assert abs(res.aic - (-2 * res.log_likelihood + 6)) < 1e-9

    def test_fixed_errors(self, y3):
        with pytest.raises(MethodIncompatibility, match="not a parameter"):
            sp.garch(y3, fixed={"delta": 1.0})
        with pytest.raises(MethodIncompatibility, match="cannot also be fixed"):
            sp.garch(y3, model="igarch", fixed={"beta[1]": 0.9})
        with pytest.raises(MethodIncompatibility, match="dict"):
            sp.garch(y3, fixed=[("omega", 0.1)])


class TestPowerAndNonlinearModels:
    def test_aparch_matches_rugarch(self, y3):
        # rugarch 1.5: ugarchspec(variance.model=list(model="apARCH",
        #   garchOrder=c(1,1)), mean.model=list(armaOrder=c(0,0)),
        #   distribution.model="norm"); ugarchfit(solver="hybrid")
        ref = dict(
            mu=0.04379084261522705, omega=0.02928169262231802,
            alpha=0.10636583056203959, beta=0.84401383429777521,
            gamma=0.43218335949809794, delta=1.61615021055404173,
        )  # fmt: skip
        se = [
            0.01587425363929564, 0.00939140007677851, 0.02087184702825636,
            0.12138852841803995, 0.02966292614915496, 0.36343198623782824,
        ]  # fmt: skip
        res = sp.garch(y3, model="aparch", presample="rugarch")
        names = ["mu", "omega", "alpha[1]", "gamma[1]", "beta[1]", "delta"]
        b = [
            ref["mu"],
            ref["omega"],
            ref["alpha"],
            ref["gamma"],
            ref["beta"],
            ref["delta"],
        ]
        assert res.log_likelihood >= -1476.752662127518 - 1e-9
        assert abs(res.log_likelihood - (-1476.752662127518)) < 1e-5
        _close_to_ref(res, names, b, se)
        # the same objective: rugarch's estimates give rugarch's likelihood
        lay = gx.Layout(True, 0, 0, (), "aparch", 1, 1, 1, "normal")
        ll = gx.filter_ext(np.array(b), y3, lay, "rugarch", False)[3].sum()
        assert abs(ll - (-1476.752662127518)) < 1e-9
        assert res.delta == res.params["delta"]

    def test_aparch_stata_start_reproduces_stata_variances(self, y3):
        # Stata 18: arch y, aparch(1) pgarch(1) from(b0, copy) iterate(0) with
        # b0 = (.0438, .106, -.432, .844, .0293, 1.616); predict h, variance
        # -> .4779547295330308 .427755399655744 .5679547501313035
        lay = gx.Layout(True, 0, 0, (), "aparch", 1, 1, 1, "normal")
        th = np.array([0.0438, 0.0293, 0.106, 0.432, 0.844, 1.616])
        s2 = gx.filter_ext(th, y3, lay, "stata", False)[0]
        # Stata evaluates E(|z| + g z)^d numerically; the first variances
        # agree to about 1e-5
        np.testing.assert_allclose(
            s2[:3],
            [0.4779547295330308, 0.427755399655744, 0.5679547501313035],
            rtol=2e-5,
        )

    def test_tgarch_matches_rugarch(self, y3):
        # rugarch: variance.model=list(model="fGARCH", submodel="TGARCH")
        res = sp.garch(y3, model="tgarch", presample="rugarch")
        names = ["mu", "omega", "alpha[1]", "gamma[1]", "beta[1]"]
        b = [0.04322900222200148, 0.03841096821827070, 0.10483287097361141,
             0.53403590000954260, 0.85977922642603677]  # fmt: skip
        se = [0.01513906169676413, 0.01045176050546750, 0.01817490101918865,
              0.11628244746075980, 0.02641961654294016]  # fmt: skip
        assert res.log_likelihood >= -1478.674461284621 - 1e-9
        # |y - mu| has a kink, so the second difference in mu depends on the
        # step: its standard error agrees to 5%, the others to 0.5%
        _close_to_ref(res, names[1:], b[1:], se[1:])
        assert abs(res.params["mu"] - b[0]) < 0.02 * se[0]
        assert abs(res.std_errors["mu"] / se[0] - 1) < 0.05
        assert res.delta == 1.0
        assert "delta" not in res.param_names

    def test_ngarch_matches_rugarch(self, y3):
        # rugarch: variance.model=list(model="fGARCH", submodel="NAGARCH")
        res = sp.garch(y3, model="ngarch", presample="rugarch")
        names = ["mu", "omega", "alpha[1]", "theta[1]", "beta[1]"]
        b = [0.04334303830897641, 0.02300139382301888, 0.10439312898974866,
             0.52678919980910976, 0.82108863931042253]  # fmt: skip
        se = [0.015957296465861647, 0.006869015274049027, 0.019740651604871155,
              0.122663577782514507, 0.029154382697712436]  # fmt: skip
        assert res.log_likelihood >= -1477.670959882514 - 1e-9
        _close_to_ref(res, names, b, se, se_rtol=1e-3)
        # persistence = alpha (1 + theta^2) + beta
        a, th, bb = res.params[["alpha[1]", "theta[1]", "beta[1]"]]
        assert abs(res.persistence - (a * (1 + th * th) + bb)) < 1e-12

    def test_aparch_in_mean_matches_rugarch(self, y3):
        # rugarch: apARCH(1,1), mean.model=list(armaOrder=c(0,0),
        #   archm=TRUE, archpow=1) -> LL -1476.239209779872
        res = sp.garch(y3, model="aparch", in_mean="sd", presample="rugarch")
        assert res.log_likelihood >= -1476.239209779872 - 1e-9
        assert abs(res.params["archm"] - 0.1166348502180720) < 0.02 * 0.113
        assert abs(res.params["delta"] - 1.6207269202541221) < 0.02 * 0.369

    def test_power_forecast_one_step_is_exact(self, y3):
        res = sp.garch(y3, model="tgarch", presample="rugarch")
        e, s = res.residuals[-1], np.sqrt(res.sigma2[-1])
        a, g, b = res.params[["alpha[1]", "gamma[1]", "beta[1]"]]
        sd_next = res.omega + a * (abs(e) - g * e) + b * s
        assert abs(res.forecast(1)[0] - sd_next**2) < 1e-12

    def test_rugarch_start_not_defined_for_gjr(self, y3):
        with pytest.raises(MethodIncompatibility, match="presample"):
            sp.garch(y3, model="gjr", presample="rugarch")


class TestSkewedT:
    def test_density_cdf_quantile_match_fgarch(self):
        # fGarch: dsstd / psstd / qsstd(c(...), nu=5, xi=1.5)
        z = np.array([-2.0, -0.3, 0.0, 0.7, 2.5])
        dens = [0.01697297140448695, 0.50333361652059483, 0.44172989332006218,
                0.23797957779465090, 0.02371345341569754]  # fmt: skip
        cdf = [0.006890563654799087, 0.427663510096818578, 0.570367748797663499,
               0.808131396354817566, 0.979126840055912329]  # fmt: skip
        qs = [-1.8522809047059858, -0.5481628581029465, -0.1528137965966057,
              1.7654287191494960]  # fmt: skip
        np.testing.assert_allclose(
            np.exp(gd.log_density(z, "skewt", (5.0, 1.5))), dens, rtol=1e-12
        )
        np.testing.assert_allclose(
            [gd.cdf(v, "skewt", (5.0, 1.5)) for v in z], cdf, rtol=1e-12
        )
        # closed form through t quantiles; at p = 0.5 the standardisation
        # (x - mean) / sd cancels about two digits, so the last bits of
        # scipy's t.ppf (which differ between builds) show at 3e-12 there
        np.testing.assert_allclose(
            [gd.quantile(p, "skewt", (5.0, 1.5)) for p in (0.01, 0.3, 0.5, 0.95)],
            qs,
            rtol=1e-11,
        )

    def test_standardised_moments(self):
        # mean zero, unit variance by construction
        m0 = gd._expect(lambda z: z, "skewt", (7.0, 0.7))
        m2 = gd._expect(lambda z: z * z, "skewt", (7.0, 0.7))
        assert abs(m0) < 1e-8 and abs(m2 - 1.0) < 1e-8

    def test_skewt_garch_matches_rugarch(self, y4):
        # rugarch: sGARCH(1,1), armaOrder=c(0,0), distribution.model="sstd"
        res = sp.garch(y4, dist="skewt", presample="rugarch")
        names = ["mu", "omega", "alpha[1]", "beta[1]", "skew", "nu"]
        b = [0.02645068936651913, 0.05530167482119446, 0.11172665136595292,
             0.83034250988141445, 0.84076064931557293, 5.51001392560736392]  # fmt: skip
        se = [
            0.02150507431691850, 0.01691057165742895, 0.02464338772338138,
            0.03457899548588338, 0.03029639917944832, 0.76330176842750885,
        ]  # fmt: skip
        assert res.log_likelihood >= -1909.223267189013 - 1e-9
        _close_to_ref(res, names, b, se, se_rtol=5e-3)
        # value at risk is the skewed-t quantile; ES below it
        q = gd.quantile(0.01, "skewt", (res.nu, res.skew))
        m = res.forecast_mean(1)[0]
        s = np.sqrt(res.forecast(1)[0])
        assert abs(res.value_at_risk(0.01) - (m + s * q)) < 1e-12
        assert res.expected_shortfall(0.01) < res.value_at_risk(0.01)


# --------------------------------------- shumway C8: TAR via sp.threshold


def sim_tar(seed=8, T=400):
    rng = np.random.default_rng(seed)
    y = np.zeros(T + 50)
    e = rng.standard_normal(T + 50)
    for t in range(2, T + 50):
        y[t] = (
            0.5 + 0.6 * y[t - 1] - 0.2 * y[t - 2]
            if y[t - 1] < 0.3
            else -0.4 - 0.3 * y[t - 1] + 0.1 * y[t - 2]
        ) + e[t]
    return y[50:]


def test_setar_is_sp_threshold_on_lags():
    # tsDyn 0.9: setar(y, m=2, thDelay=0, trim=0.15) and NTS::uTAR(y, p1=2,
    # p2=2, d=1): threshold 0.28512682315915999, SSR 407.2807984854013,
    # low regime (0.56681373772412114, 0.62295082520499601,
    # -0.19993461782027130), high regime (-0.06177140437800318,
    # -0.56646110275063755, 0.16955459574646006)
    y = sim_tar()
    df = pd.DataFrame({"y": y[2:], "l1": y[1:-1], "l2": y[:-2]})
    fit = sp.threshold("y ~ l1 + l2", df, "l1", trim=0.15, vce="ols")
    assert abs(fit.model_info["threshold"] - 0.28512682315915999) < 1e-12
    reg = fit.model_info["regimes"]
    np.testing.assert_allclose(
        reg["below"], [0.56681373772412114, 0.62295082520499601, -0.19993461782027130],
        rtol=1e-10,
    )  # fmt: skip
    np.testing.assert_allclose(
        reg["above"], [-0.06177140437800318, -0.56646110275063755, 0.16955459574646006],
        rtol=1e-10,
    )  # fmt: skip


# ------------------------------------------- new functions: edge cases


def test_keenan_constant_is_f_test_of_squared_fit():
    # identity: with an intercept, Keenan's statistic is the F test of
    # adding the squared fitted value to the AR(m) regression
    rng = np.random.default_rng(3)
    y = rng.standard_normal(200).cumsum() * 0.05 + rng.standard_normal(200)
    m = 2
    res = sp.keenan_test(y, order=m)
    X = np.column_stack([np.ones(198), y[1:-1], y[:-2]])
    t = y[2:]
    fit = X @ np.linalg.lstsq(X, t, rcond=None)[0]
    rss0 = np.sum((t - fit) ** 2)
    X1 = np.column_stack([X, fit**2])
    rss1 = np.sum((t - X1 @ np.linalg.lstsq(X1, t, rcond=None)[0]) ** 2)
    df2 = 200 - 2 * m - 2
    assert abs(res.statistic - (rss0 - rss1) / (rss1 / df2)) < 1e-9 * res.statistic


def test_nonlinear_tests_reject_bad_input():
    with pytest.raises(MethodIncompatibility, match="positive integer"):
        sp.tsay_test(np.arange(50.0) ** 0.5, order=0)
    with pytest.raises(MethodIncompatibility, match="missing"):
        sp.keenan_test(np.array([1.0, np.nan, 2.0] * 20), order=1)


def test_acd_unconditional_mean_and_forecast():
    rng = np.random.default_rng(2)
    x = np.empty(1500)
    psi = prev = 1.0
    for t in range(1500):
        psi = 0.2 + 0.1 * prev + 0.7 * psi
        prev = x[t] = psi * rng.exponential()
    fit = sp.acd(x)
    w, a, b = fit.params
    assert abs(fit.unconditional_mean - w / (1 - a - b)) < 1e-12
    f = fit.forecast(3)
    # multi-step forecasts follow psi_{h+1} = w + (a + b) psi_h
    assert abs(f[1] - (w + (a + b) * f[0])) < 1e-12
    assert abs(f[0] - (w + a * x[-1] + b * fit.psi[-1])) < 1e-12


def test_acd_rejects_nonpositive_durations():
    with pytest.raises(MethodIncompatibility, match="positive"):
        sp.acd(np.r_[np.ones(50), 0.0])
    with pytest.raises(MethodIncompatibility, match="order"):
        sp.acd(np.ones(60) + np.arange(60) % 3, order=(0, 1))


def test_phillips_ouliaris_zt_without_lags_is_df_t():
    # identity: with no Bartlett lags Z(t) is the Dickey-Fuller t ratio of
    # the residual autoregression (residual variance with divisor n)
    rng = np.random.default_rng(5)
    x = np.cumsum(rng.standard_normal(200))
    df = pd.DataFrame({"y": x + rng.standard_normal(200), "x": x})
    res = sp.phillips_ouliaris(df, test="Zt", lags=0)
    X = np.column_stack([np.ones(200), x])
    u = df["y"].to_numpy() - X @ np.linalg.lstsq(X, df["y"].to_numpy(), rcond=None)[0]
    a = (u[:-1] @ u[1:]) / (u[:-1] @ u[:-1])
    e = u[1:] - a * u[:-1]
    t = (a - 1) / np.sqrt((e @ e / 199) / (u[:-1] @ u[:-1]))
    assert abs(res.statistic - t) < 1e-10 * abs(t)


def test_phillips_ouliaris_errors():
    df = pd.DataFrame({"y": np.arange(40.0), "x": np.arange(40.0) ** 1.1})
    with pytest.raises(MethodIncompatibility, match="test="):
        sp.phillips_ouliaris(df, test="ADF")
    with pytest.raises(MethodIncompatibility, match="at least two"):
        sp.phillips_ouliaris(df, ["y"])
