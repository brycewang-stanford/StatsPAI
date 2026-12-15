"""Limited-dependent-variable fixes from the Dec 2026 textbook reports.

Verbeek C1 / D1, Cameron-Trivedi C6, Kohler-Kreuter B3 / C4, Train A1 / B1 /
B2 / C1 / C2, Hardin-Hilbe C8, Gould B2 / C4. The reference numbers come
from Stata 18 on the deterministic data below (the commands are quoted next
to each number); the data are written by ``_frame`` / ``_choice_frame`` and
were exported to CSV for Stata.
"""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import optimize

import statspai as sp
from statspai.exceptions import MethodIncompatibility

# Stata reports to 12 decimals; Newton converges to ~1e-10 on these fits.
TOL = 1e-6


def _frame(n=80):
    i = np.arange(n)
    x1 = ((i * 37) % 17) / 4.0
    x2 = ((i * 11) % 7) - 3.0
    u = ((i * 53) % 29) / 29.0 - 0.5
    v = ((i * 19) % 23) / 23.0 - 0.5
    lat = 0.5 * x1 - 0.4 * x2 + 3.0 * u
    y = np.digitize(lat, [0.0, 1.0, 2.5]) + 1  # ordinal 1..4
    m = np.where(lat + 2 * v > 2.0, 3, np.where(lat - 2 * v < 0.5, 1, 2))
    b = (lat + 2 * v > 1.2).astype(int)
    return pd.DataFrame({"y": y, "m": m, "b": b, "x1": x1, "x2": x2})


def _choice_frame(n_cases=40):
    rows = []
    for c in range(n_cases):
        u = []
        for a in range(3):
            i = 3 * c + a
            p = ((i * 29) % 13) / 4.0
            q = ((i * 17) % 11) / 5.0 - 1.0
            e = ((i * 41) % 31) / 31.0 * 3.0
            u.append(-0.6 * p + 0.8 * q + e)
            rows.append({"case": c, "alt": a + 1, "p": p, "q": q, "inc": (c % 7) + 1.0})
        best = int(np.argmax(u))
        for a in range(3):
            rows[3 * c + a]["ch"] = int(a == best)
    d = pd.DataFrame(rows)
    d.loc[d.case == 0, "ch"] = 0  # an all-negative case: dropped by clogit
    return d


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


# ---------------------------------------------------------------- ordered


class TestCutpointsOnly:
    """Verbeek C1, Cameron-Trivedi C6: ``oprobit y`` / ``ologit y``."""

    def test_oprobit_intercept_only_matches_stata(self):
        # Stata 18: oprobit y
        r = _quiet(sp.oprobit, "y ~ 1", data=_frame())
        ref = [-0.797776846125, -0.094137414324, 1.213339622489]
        np.testing.assert_allclose(r.params.to_numpy(), ref, atol=TOL)
        assert list(r.params.index) == ["/cut1", "/cut2", "/cut3"]
        assert r.std_errors["/cut1"] == pytest.approx(0.157598686580, abs=TOL)
        assert r.std_errors["/cut3"] == pytest.approx(0.184879194137, abs=TOL)
        assert r.model_info["ll"] == pytest.approx(-102.811579420900, abs=TOL)

    def test_ologit_empty_regressor_list_matches_stata(self):
        # Stata 18: ologit y
        r = _quiet(sp.ologit, data=_frame(), y="y", x=[])
        ref = [-1.309921382335, -0.150282203049, 2.065455299705]
        np.testing.assert_allclose(r.params.to_numpy(), ref, atol=TOL)
        assert r.std_errors["/cut1"] == pytest.approx(0.273306687230, abs=TOL)
        assert r.std_errors["/cut3"] == pytest.approx(0.353829928290, abs=TOL)

    def test_cutpoint_model_is_its_own_null(self):
        r = _quiet(sp.ologit, "y ~ 1", data=_frame())
        # the null model is the cutpoint-only model: LR = 0, pseudo-R2 = 0
        assert r.model_info["ll"] == pytest.approx(r.model_info["ll_null"], abs=1e-9)
        assert r.model_info["lr_df"] == 0
        assert np.isnan(r.model_info["lr_pvalue"])  # Stata: Prob > chi2 = .
        # cutpoints are F^{-1} of the cumulative shares (closed form)
        shares = np.cumsum(_frame().y.value_counts(normalize=True).sort_index())
        logits = np.log(shares[:3] / (1 - shares[:3])).to_numpy()
        np.testing.assert_allclose(r.params.to_numpy(), logits, atol=1e-8)
        assert "Pseudo R-squared" in r.summary()
        pred = r.predict()
        np.testing.assert_allclose(pred.sum(axis=1), 1.0, atol=1e-12)


# ---------------------------------------------------------------- D1


class TestUniformFitStatistics:
    """Verbeek D1: the keys of logit and of ordered / multinomial fits."""

    KEYS = ("Pseudo R-squared", "Log-Likelihood", "Log-Lik. (null)", "LR chi2")

    def test_ologit_header_matches_stata(self):
        # Stata 18: ologit y x1 x2 -> e(chi2) e(ll_0) e(r2_p) e(df_m)
        r = _quiet(sp.ologit, "y ~ x1 + x2", data=_frame())
        mi = r.model_info
        assert mi["lr_chi2"] == pytest.approx(47.018894627860, abs=TOL)
        assert mi["ll_null"] == pytest.approx(-102.811579420900, abs=TOL)
        assert r.diagnostics["Pseudo R-squared"] == pytest.approx(
            0.228665364800, abs=TOL
        )
        assert mi["lr_df"] == 2

    def test_mlogit_header_matches_stata(self):
        # Stata 18: mlogit m x1 x2 -> e(chi2) e(ll_0) e(r2_p) e(df_m)
        r = _quiet(sp.mlogit, "m ~ x1 + x2", data=_frame())
        assert r.model_info["lr_chi2"] == pytest.approx(73.602427638765, abs=TOL)
        assert r.model_info["ll_null"] == pytest.approx(-86.005647681528, abs=TOL)
        assert r.model_info["pseudo_r2"] == pytest.approx(0.427892990884, abs=TOL)
        assert r.model_info["lr_df"] == 4

    def test_clogit_header_matches_stata(self):
        # Stata 18: clogit ch p q, group(case)
        r = _quiet(sp.clogit, "ch ~ p + q", data=_choice_frame(), group="case")
        assert r.model_info["lr_chi2"] == pytest.approx(32.801875356769, abs=TOL)
        assert r.model_info["ll_null"] == pytest.approx(-42.845879258056, abs=TOL)
        assert r.diagnostics["Pseudo R-squared"] == pytest.approx(
            0.382789149444, abs=TOL
        )

    def test_same_keys_as_logit(self):
        d = _frame()
        fits = [
            _quiet(sp.logit, "b ~ x1 + x2", data=d),
            _quiet(sp.oprobit, "y ~ x1 + x2", data=d),
            _quiet(sp.mlogit, "m ~ x1 + x2", data=d),
            _quiet(sp.clogit, "ch ~ p + q", data=_choice_frame(), group="case"),
        ]
        for r in fits:
            for key in self.KEYS:
                assert key in r.diagnostics, (r.model_info["model_type"], key)
            for key in ("ll", "ll_null", "lr_chi2", "pseudo_r2"):
                assert key in r.model_info, (r.model_info["model_type"], key)
            # LR = 2 (ll - ll_0), an identity
            assert r.model_info["lr_chi2"] == pytest.approx(
                2 * (r.model_info["ll"] - r.model_info["ll_null"]), rel=1e-12
            )


# ---------------------------------------------------------------- B3


class TestMlogitBasePosition:
    def test_position_that_is_also_an_outcome_value_warns(self):
        d = _frame()
        with pytest.warns(UserWarning, match="base_value=1"):
            r = sp.mlogit("m ~ x1 + x2", data=d, base=1)
        assert r.model_info["base_category"] == 2  # position 1 of 1, 2, 3

    def test_base_value_matches_stata_baseoutcome(self):
        # Stata 18: mlogit m x1 x2, baseoutcome(1)
        r = _quiet(sp.mlogit, "m ~ x1 + x2", data=_frame(), base_value=1)
        assert r.params["[2]x1"] == pytest.approx(1.989705639148, abs=TOL)
        assert r.params["[3]x2"] == pytest.approx(-1.915097761522, abs=TOL)

    def test_no_warning_when_position_and_value_agree_or_default(self):
        d = _frame().assign(m=lambda f: f.m - 1)  # outcome 0, 1, 2
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            warnings.simplefilter("ignore", DeprecationWarning)
            sp.mlogit("m ~ x1 + x2", data=d, base=1)  # position 1 is value 1
            sp.mlogit("m ~ x1 + x2", data=_frame())  # default base=0


# ---------------------------------------------------------------- C4


class TestLogitOddsRatios:
    def test_odds_ratio_table_matches_stata(self):
        # Stata 18: logit b x1 x2, or  (r(table) rows 1, 2, 5, 6)
        r = _quiet(sp.logit, "b ~ x1 + x2", data=_frame(), odds_ratio=True)
        t = r.odds_ratios()
        assert t.loc["x1", "Odds ratio"] == pytest.approx(1.146279223496, abs=TOL)
        assert t.loc["x1", "Std. err."] == pytest.approx(0.242083528540, abs=TOL)
        assert t.loc["x2", "Odds ratio"] == pytest.approx(0.552108505038, abs=TOL)
        np.testing.assert_allclose(
            t.loc["x1"].iloc[4:].to_numpy(float),
            [0.757747580776, 1.734028707652],
            atol=TOL,
        )
        np.testing.assert_allclose(
            t.loc["x2"].iloc[4:].to_numpy(float),
            [0.414844514998, 0.734790482494],
            atol=TOL,
        )
        # the coefficients stay log-odds
        assert r.params["x1"] == pytest.approx(np.log(1.146279223496), abs=TOL)

    def test_summary_prints_the_table_only_when_asked(self):
        d = _frame()
        with_or = _quiet(sp.logit, "b ~ x1 + x2", data=d, odds_ratio=True)
        plain = _quiet(sp.logit, "b ~ x1 + x2", data=d)
        assert "Odds ratios" in with_or.summary()
        assert "Odds ratios" not in plain.summary()
        # exp(b) is an odds ratio after any logit fit
        np.testing.assert_allclose(
            plain.odds_ratios()["Odds ratio"], np.exp(plain.params), rtol=1e-12
        )
        # same table at another level: exp of the coefficient interval
        ci = plain.conf_int(alpha=0.1).to_numpy()
        np.testing.assert_allclose(
            plain.odds_ratios(alpha=0.1).iloc[:, 4:].to_numpy(), np.exp(ci), rtol=1e-10
        )
        assert pickle.loads(pickle.dumps(with_or)).odds_ratios().shape == (3, 6)

    def test_probit_has_no_odds_ratios(self):
        r = _quiet(sp.probit, "b ~ x1 + x2", data=_frame())
        assert not hasattr(r, "odds_ratios")


# ---------------------------------------------------------------- Gould C4


@pytest.mark.parametrize(
    "fn, ref",
    [
        # Stata 18: logit b x1 x2, vce(opg)
        (
            sp.logit,
            {"x1": 0.211572629662, "x2": 0.155776564423, "Intercept": 0.440652962913},
        ),
        # Stata 18: probit b x1 x2, vce(opg)
        (
            sp.probit,
            {"x1": 0.127179454978, "x2": 0.088653028305, "Intercept": 0.261078696717},
        ),
    ],
)
def test_binary_opg_standard_errors_match_stata(fn, ref):
    r = _quiet(fn, "b ~ x1 + x2", data=_frame(), robust="opg")
    for name, se in ref.items():
        assert r.std_errors[name] == pytest.approx(se, abs=TOL)


# ---------------------------------------------------------------- Gould B2


class TestFewClusterReportAfterLogit:
    def _fit(self):
        d = _frame().assign(g=lambda f: np.arange(len(f)) % 5)
        return d, _quiet(sp.logit, "b ~ x1 + x2", data=d, cluster="g")

    def test_summary_emits_no_degradation_warning(self):
        from statspai.workflow._degradation import WorkflowDegradedWarning

        d, r = self._fit()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            text = r.summary()
            rep = r.report(data=d)
        assert not [
            w for w in caught if issubclass(w.category, WorkflowDegradedWarning)
        ]
        assert "score bootstrap" in text
        assert rep["status"] == "caution"
        assert not rep.get("degradations")

    def test_report_p_values_are_the_score_bootstrap(self):
        d, r = self._fit()
        rep = r.report(data=d)
        got = rep["alternatives"]["wild_cluster_bootstrap_p"]
        for t in ("x1", "x2"):
            direct = sp.wild_cluster_boot(r, d, "g", variable=t, seed=0)
            assert got[t]["p_boot"] == pytest.approx(direct["p_boot"], abs=0)
            assert got[t]["n_boot"] == 32  # 2**5 enumerated


# ---------------------------------------------------------------- clogit


class TestClogitPredict:
    """Train A1 / B1: Stata ``predict pc1`` / ``xb`` after clogit."""

    def _fit(self):
        d = _choice_frame()
        return d, _quiet(sp.clogit, "ch ~ p + q", data=d, group="case")

    def test_default_is_pc1_as_stata(self):
        d, r = self._fit()
        # Stata 18: clogit ch p q, group(case); predict pc, pc1; predict xb, xb
        # rows 1 (the dropped all-negative case 0), 4, 5, 120
        ref = [0.263898243962, 0.092492693068, 0.008991921471, 0.183838675224]
        np.testing.assert_allclose(r.predict()[[0, 3, 4, 119]], ref, atol=TOL)
        np.testing.assert_allclose(r.predict(d)[[0, 3, 4, 119]], ref, atol=TOL)
        assert r.predict(what="link")[3] == pytest.approx(-1.948307883361, abs=TOL)
        np.testing.assert_allclose(r.predict(), r.predicted_probs.to_numpy())

    def test_probabilities_sum_to_one_within_case_on_new_data(self):
        d, r = self._fit()
        new = d[d.case.isin([5, 6])].assign(p=lambda f: 2 * f.p)
        pr = r.predict(newdata=new)
        np.testing.assert_allclose(
            pd.Series(pr).groupby(new.case.to_numpy()).sum(), 1.0, atol=1e-12
        )
        eta = new[["p", "q"]].to_numpy() @ r.params.to_numpy()
        np.testing.assert_allclose(r.predict(new, what="xb"), eta, rtol=1e-12)

    def test_alt_layout_matches_cmclogit(self):
        d = _choice_frame()
        r = _quiet(
            sp.clogit, "ch ~ p", data=d, group="case", alt="alt", case_vars=["inc"]
        )
        # Stata 18: cmset case alt; cmclogit ch p, casevars(inc); predict pa
        ref = [0.669684289283, 0.160650933174, 0.030865643653, 0.808483423173]
        np.testing.assert_allclose(r.predict(d)[[0, 3, 4, 5]], ref, atol=TOL)
        assert r.predict()[119] == pytest.approx(0.145528015790, abs=TOL)

    def test_refusals(self):
        d, r = self._fit()
        with pytest.raises(MethodIncompatibility, match="not available after clogit"):
            r.predict(what="confidence")
        with pytest.raises(MethodIncompatibility, match="not in the new data"):
            r.predict(d.drop(columns="case"))
        with pytest.warns(UserWarning, match="missing prediction"):
            out = r.predict(d.assign(p=np.where(d.index == 4, np.nan, d.p)))
        assert np.isnan(out[4]) and np.isfinite(out[3])


# ---------------------------------------------------------------- mixlogit


def test_mixlogit_uniform_recovers_the_closed_form_likelihood():
    """Train C1: uniform random coefficient.

    Binary choice with one regressor: the mixed probability of a
    Unif(m - s, m + s) coefficient is
    [softplus((m + s) d) - softplus((m - s) d)] / (2 s d), so the exact
    likelihood is available and the simulated estimate must be (close to)
    its maximiser.
    """
    n = 400
    i = np.arange(n)
    d = ((i * 37) % 41) / 10.0 - 2.0
    u = ((i * 53) % 97 + 0.5) / 97.0
    v = ((i * 29) % 89 + 0.5) / 89.0
    beta = 1.0 + 1.5 * (2 * u - 1)
    y1 = (np.log(v / (1 - v)) < beta * d).astype(float)
    rows = []
    for k in range(n):
        rows += [
            {"ch": k, "x": 0.0, "y": 1 - y1[k]},
            {"ch": k, "x": d[k], "y": y1[k]},
        ]
    long = pd.DataFrame(rows)
    keep = np.abs(d) > 1e-12

    def exact_ll(th):
        m, s = th[0], abs(th[1])
        dd = d[keep]
        p1 = (np.logaddexp(0, (m + s) * dd) - np.logaddexp(0, (m - s) * dd)) / (
            2 * s * dd
        )
        yy = y1[keep]
        return np.sum(yy * np.log(p1) + (1 - yy) * np.log(1 - p1)) + np.sum(
            ~keep
        ) * np.log(0.5)

    best = optimize.minimize(
        lambda th: -exact_ll(th),
        [0.5, 0.5],
        method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 5000},
    )
    r = sp.mixlogit(
        long, y="y", chid="ch", x_random=["x"], random_dist={"x": "uniform"},
        n_draws=500,
    )  # fmt: skip
    est = r.params.to_numpy()
    # simulation error of 500 Halton draws: ~1e-2 in the estimates
    np.testing.assert_allclose(est, best.x, atol=0.03)
    # the estimate is a near-maximiser of the exact likelihood
    assert exact_ll(est) == pytest.approx(-best.fun, abs=1e-3)
    assert r.model_info["log_likelihood"] == pytest.approx(-best.fun, abs=2e-2)


def test_mixlogit_rejects_unknown_distribution_by_name():
    long = pd.DataFrame(
        {"ch": [0, 0, 1, 1], "x": [0.0, 1.0, 0.0, 2.0], "y": [0, 1, 1, 0]}
    )
    with pytest.raises(ValueError, match="'uniform'"):
        sp.mixlogit(long, y="y", chid="ch", x_random=["x"], random_dist={"x": "beta"})


# ---------------------------------------------------------------- mprobit


def _mprobit_long(outcome, alts):
    d = _frame()
    long = pd.DataFrame(
        {"case": np.repeat(d.index, len(alts)), "alt": np.tile(alts, len(d))}
    ).merge(d[[outcome, "x1", "x2"]], left_on="case", right_index=True)
    long["ch"] = (long.alt == long[outcome]).astype(int)
    return long


class TestMprobitPredict:
    """Train C2: probabilities on new data and at given parameters."""

    def _fit(self):
        long = _mprobit_long("m", [1, 2, 3])
        r = _quiet(
            sp.mprobit, long, y="ch", case_vars=["x1", "x2"], chid="case",
            alt="alt", correlation="independent", stddev="homoskedastic",
        )  # fmt: skip
        return long, r

    def test_new_data_matches_stata(self):
        long, r = self._fit()
        # Stata 18: mprobit m x1 x2, baseoutcome(1) intpoints(30)
        assert r.model_info["ll"] == pytest.approx(-49.51607175135359, abs=1e-7)
        # replace x1 = 2*x1; predict q1 q2 q3, pr
        p = r.predict(newdata=long.assign(x1=2 * long.x1).drop(columns="ch"))
        np.testing.assert_allclose(
            p.iloc[0], [0.024686875660, 0.123887605219, 0.851425519121], atol=TOL
        )
        np.testing.assert_allclose(
            p.iloc[1], [0.556110452981, 0.354946862151, 0.088942684867], atol=TOL
        )
        assert p["1"].mean() == pytest.approx(0.158649554295, abs=TOL)
        assert p["3"].mean() == pytest.approx(0.171708454839, abs=TOL)

    def test_in_sample_and_given_parameters(self):
        long, r = self._fit()
        np.testing.assert_allclose(
            r.predict().to_numpy(), r.model_info["probabilities"].to_numpy(), atol=0
        )
        # at all-zero parameters the three alternatives are exchangeable
        p0 = r.predict(params=r.params * 0.0)
        np.testing.assert_allclose(p0.to_numpy(), 1.0 / 3.0, atol=1e-7)
        xb = r.predict(params=r.params.to_numpy(), what="xb")
        assert (xb["1"] == 0).all()  # base alternative
        with pytest.raises(MethodIncompatibility, match="params="):
            r.predict(params=[1.0, 2.0])

    def test_new_data_must_list_every_alternative(self):
        long, r = self._fit()
        with pytest.raises(MethodIncompatibility, match="exactly once"):
            r.predict(long[long.alt != 3])


def test_mprobit_two_alternatives_matches_stata():
    """Hardin-Hilbe C8: Stata mprobit fits two outcomes (probit x sqrt 2)."""
    long = _mprobit_long("b", [0, 1])
    r = _quiet(sp.mprobit, long, y="ch", case_vars=["x1", "x2"], chid="case", alt="alt")
    # Stata 18: mprobit b x1 x2, baseoutcome(0)
    assert r.model_info["ll"] == pytest.approx(-44.349293372368, abs=1e-7)
    assert r.params["1:x1"] == pytest.approx(0.127182995332, abs=TOL)
    assert r.params["1:_cons"] == pytest.approx(-0.281036341598, abs=TOL)
    # numerical observed information: SEs to ~1e-8 relative
    assert r.std_errors["1:x1"] == pytest.approx(0.175766130133, rel=1e-6)
    assert r.std_errors["1:_cons"] == pytest.approx(0.403966561573, rel=1e-6)


def test_old_diagnostic_keys_still_answer_with_a_deprecation_warning():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=300)})
    df["y"] = np.digitize(df.x + rng.normal(size=300), [-0.5, 0.5])
    d = sp.ologit("y ~ x", data=df).diagnostics
    assert "McFadden_pseudo_R2" not in list(d)
    with pytest.warns(DeprecationWarning, match="Pseudo R-squared"):
        assert d["McFadden_pseudo_R2"] == d["Pseudo R-squared"]
    with pytest.warns(DeprecationWarning, match="Log-Lik"):
        assert d.get("Log-Likelihood_0") == d["Log-Lik. (null)"]
    assert d.get("no such key", 7) == 7
