"""Textbook problem reports, December 2026 (batch infer_misc).

Every reference number below was produced by Stata 18 or R on the same
data, which the tests rebuild from a fixed seed (rounded so that the CSV
handed to the reference software holds exactly these values). The command
that produced each number is in the comment next to it.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import (
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)

# --------------------------------------------------------------------- #
#  Data
# --------------------------------------------------------------------- #


def _iv_fw_data() -> pd.DataFrame:
    rng = np.random.default_rng(20261208)
    n = 30
    z = rng.integers(0, 2, n).astype(float)
    u = rng.normal(size=n)
    d = ((z + 0.8 * u + rng.normal(size=n)) > 0.5).astype(float)
    x1 = np.round(rng.normal(size=n), 3)
    y = np.round(1 + 0.5 * d + 0.3 * x1 + u, 3)
    wt = rng.integers(1, 5, n)
    g = np.repeat(np.arange(10), 3)
    return pd.DataFrame(dict(y=y, d=d, z=z, x1=x1, wt=wt, g=g))


def _ipw_data() -> pd.DataFrame:
    rng = np.random.default_rng(81208)
    n = 80
    x1 = np.round(rng.normal(size=n), 4)
    x2 = np.round(rng.normal(size=n), 4)
    t = (rng.random(n) < 1 / (1 + np.exp(-(0.3 + 1.2 * x1 - 0.8 * x2)))).astype(int)
    y = np.round(1 + 0.5 * t + x1 + 0.5 * x2 + rng.normal(size=n), 4)
    return pd.DataFrame({"y": y, "t": t, "x1": x1, "x2": x2})


def _med_data() -> pd.DataFrame:
    rng = np.random.default_rng(1208)
    n = 120
    x = np.round(rng.normal(size=n), 4)
    a = (rng.random(n) < 0.5).astype(int)
    m = np.round(0.3 + 0.6 * a + 0.4 * x + rng.normal(size=n), 4)
    y = np.round(1 + 0.4 * a + 0.7 * m + 0.2 * x + rng.normal(size=n), 4)
    return pd.DataFrame({"y": y, "a": a, "m": m, "x": x})


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


# --------------------------------------------------------------------- #
#  causal_b:gerber-green C3 -- frequency weights in sp.ivreg / sp.iv
# --------------------------------------------------------------------- #

# Stata 18 on the same 30 rows, `ivregress 2sls y x1 (d=z) [fw=wt], small`
# with no vce / vce(robust) / vce(cluster g): b, se(d), se(x1), se(_cons).
_FW_B_D = 0.656266373439
_FW_SE = {
    "classical": (0.248482115117, 0.129317629604, 0.122247165020),
    "robust": (0.237432994585, 0.155515498619, 0.136286914585),
    "cluster": (0.332245406544, 0.205611773301, 0.238777052536),
}


@pytest.mark.parametrize(
    "kind, opts",
    [
        ("classical", {}),
        ("robust", {"vce": "robust"}),
        ("cluster", {"cluster": "g"}),
    ],
)
def test_ivreg_frequency_weights_match_stata(kind, opts):
    df = _iv_fw_data()
    r = _quiet(
        sp.ivreg,
        "y ~ (d ~ z) + x1",
        df,
        weights="wt",
        weights_as="frequency",
        **opts,
    )
    # 1e-9: the printed Stata values carry 12 decimals
    assert r.params["d"] == pytest.approx(_FW_B_D, abs=1e-9)
    se_d, se_x1, se_c = _FW_SE[kind]
    assert r.std_errors["d"] == pytest.approx(se_d, abs=1e-9)
    assert r.std_errors["x1"] == pytest.approx(se_x1, abs=1e-9)
    assert r.std_errors["Intercept"] == pytest.approx(se_c, abs=1e-9)
    # e(N) is the sum of the weights; 30 rows of data behind it
    assert r.data_info["nobs"] == int(df["wt"].sum()) == 69
    assert r.model_info["n_rows"] == 30
    assert r.model_info["weights_as"] == "frequency"


def test_iv_liml_frequency_weights_large_sample_match_stata():
    df = _iv_fw_data()
    # Stata: ivregress liml y x1 (d=z) [fw=wt]  (no small)
    r = _quiet(
        sp.iv,
        "y ~ (d ~ z) + x1",
        data=df,
        method="liml",
        weights="wt",
        weights_as="frequency",
        small=False,
    )
    assert r.params["d"] == pytest.approx(_FW_B_D, abs=1e-9)
    assert r.std_errors["d"] == pytest.approx(0.243020302760, abs=1e-9)
    assert r.std_errors["x1"] == pytest.approx(0.126475136787, abs=1e-9)
    assert r.std_errors["Intercept"] == pytest.approx(0.119560086008, abs=1e-9)


def test_ivreg_frequency_cr2_equals_expanded_rows():
    # [fw=] is replication: the CR2 variance of the weighted call is the
    # one of the data with each row repeated w times (identity)
    df = _iv_fw_data()
    expanded = df.loc[df.index.repeat(df["wt"])].reset_index(drop=True)
    a = _quiet(
        sp.ivreg,
        "y ~ (d ~ z) + x1",
        df,
        weights="wt",
        weights_as="frequency",
        vce="cr2",
        cluster="g",
    )
    b = _quiet(sp.ivreg, "y ~ (d ~ z) + x1", expanded, vce="cr2", cluster="g")
    np.testing.assert_allclose(a.std_errors.values, b.std_errors.values, rtol=1e-12)


def test_iv_frequency_weights_refuse_fractions():
    df = _iv_fw_data()
    with pytest.raises(MethodIncompatibility, match="whole numbers"):
        sp.iv(
            "y ~ (d ~ z) + x1",
            data=df,
            weights=df["wt"] + 0.5,
            weights_as="frequency",
        )


def test_iv_frequency_weights_with_absorbed_effects_are_repeated_rows():
    df = _iv_fw_data()
    rows = df.loc[df.index.repeat(df["wt"].astype(int))].reset_index(drop=True)
    fml = "y ~ (d ~ z) + x1"
    a = _quiet(sp.iv, fml, data=df, weights="wt", weights_as="frequency", absorb="g")
    b = _quiet(sp.iv, fml, data=rows, absorb="g")
    np.testing.assert_allclose(a.params, b.params, rtol=1e-11)
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-11)
    assert a.data_info["nobs"] == len(rows)


def test_iv_unweighted_fit_unchanged_by_frequency_support():
    # the frequency path is opt-in: an unweighted call gives the same
    # numbers as the expanded-data identity with all weights one
    df = _iv_fw_data().assign(one=1)
    a = _quiet(sp.ivreg, "y ~ (d ~ z) + x1", df)
    b = _quiet(sp.ivreg, "y ~ (d ~ z) + x1", df, weights="one", weights_as="frequency")
    np.testing.assert_allclose(a.std_errors.values, b.std_errors.values, rtol=1e-12)
    assert b.data_info["nobs"] == a.data_info["nobs"] == 30


# --------------------------------------------------------------------- #
#  causal_b:gertler D1 / gen_a:greene B2 -- documented vce / small
# --------------------------------------------------------------------- #


def test_ivreg_unknown_vce_lists_its_own_variances():
    df = _iv_fw_data()
    with pytest.raises(MethodIncompatibility) as info:
        sp.ivreg("y ~ (d ~ z) + x1", df, vce="foo")
    for kind in ("cr2", "cr3", "wild", "conley", "hc3"):
        assert repr(kind) in str(info.value)
    assert "cr2" in sp.ivreg.__doc__ and "conley" in sp.ivreg.__doc__


def test_iv_docstrings_name_small():
    import statspai.iv as iv_pkg

    assert "small" in iv_pkg.__doc__
    assert "small" in iv_pkg._dispatch.__doc__


# --------------------------------------------------------------------- #
#  causal_b:wodtke-zhou B1 / B2 -- ipw truncation by arm, POmeans
# --------------------------------------------------------------------- #


def test_ipw_truncation_within_arm_matches_stata_centile():
    df = _ipw_data()
    # Stata: logit t x1 x2; predict ph, pr; gen w = t/ph + (1-t)/(1-ph);
    # forval d = 0/1 { centile w if t == `d', c(5 95); replace w = r(c_1)
    # if w < r(c_1) & t == `d'; replace w = r(c_2) if w > r(c_2) & t == `d' }
    # regress y t [pw=w]  ->  _b[t] = .277455283611
    r = _quiet(
        sp.ipw,
        df,
        "y",
        "t",
        ["x1", "x2"],
        truncate=(0.05, 0.95),
        truncate_by="arm",
        truncate_quantile="centile",
        n_bootstrap=0,
    )
    # 1e-8: the two logit fits converge to different last digits
    assert r.estimate == pytest.approx(0.277455283611, abs=1e-8)
    bounds = r.model_info["truncation_bounds"]
    # centile w if t == 0 / 1, c(5 95)
    assert bounds["control"][0] == pytest.approx(1.023080762235, abs=1e-8)
    assert bounds["control"][1] == pytest.approx(7.314829074681, abs=1e-8)
    assert bounds["treated"][0] == pytest.approx(1.025959414580, abs=1e-8)
    assert bounds["treated"][1] == pytest.approx(4.706448330416, abs=1e-8)


def test_ipw_default_truncation_unchanged():
    df = _ipw_data()
    a = _quiet(sp.ipw, df, "y", "t", ["x1", "x2"], truncate=(0.05, 0.95), n_bootstrap=0)
    b = _quiet(
        sp.ipw,
        df,
        "y",
        "t",
        ["x1", "x2"],
        truncate=(0.05, 0.95),
        truncate_by="pooled",
        truncate_quantile="order_statistic",
        n_bootstrap=0,
    )
    assert a.estimate == b.estimate
    assert isinstance(a.model_info["truncation_bounds"], tuple)


def test_ipw_truncate_options_validated():
    df = _ipw_data()
    with pytest.raises(MethodIncompatibility, match="truncate_by"):
        sp.ipw(df, "y", "t", ["x1", "x2"], truncate=(0.01, 0.99), truncate_by="x")
    with pytest.raises(MethodIncompatibility, match="was not given"):
        sp.ipw(df, "y", "t", ["x1", "x2"], truncate_by="arm")
    with pytest.raises(MethodIncompatibility, match="truncate_quantile"):
        sp.ipw(
            df,
            "y",
            "t",
            ["x1", "x2"],
            truncate=(0.01, 0.99),
            truncate_quantile="type7",
        )


def test_ipw_potential_outcome_means_match_teffects():
    df = _ipw_data()
    # Stata: teffects ipw (y) (t x1 x2), pomeans
    #   POmeans 0.t = .807707893660, 1.t = 1.103831238531
    r = _quiet(sp.ipw, df, "y", "t", ["x1", "x2"], n_bootstrap=0)
    pom = r.model_info["potential_outcome_means"]
    assert pom[0] == pytest.approx(0.807707893660, abs=1e-8)
    assert pom[1] == pytest.approx(1.103831238531, abs=1e-8)
    assert r.estimate == pytest.approx(pom[1] - pom[0], abs=1e-14)
    # teffects ipw (y) (t x1 x2), atet: POmean = 1.058404; ATET .379753564280
    att = _quiet(sp.ipw, df, "y", "t", ["x1", "x2"], estimand="ATT", n_bootstrap=0)
    assert att.model_info["potential_outcome_means"][0] == pytest.approx(
        1.058404, abs=1e-6
    )
    assert att.estimate == pytest.approx(0.379753564280, abs=1e-8)


def test_g_computation_potential_outcome_means_match_margins():
    df = _ipw_data()
    # Stata: regress y i.t x1 x2; margins t  ->  .987183928533, 1.026308571467
    g = _quiet(sp.g_computation, df, "y", "t", ["x1", "x2"], n_boot=20, seed=1)
    pom = g.model_info["potential_outcome_means"]
    assert pom[0] == pytest.approx(0.987183928533, abs=1e-10)
    assert pom[1] == pytest.approx(1.026308571467, abs=1e-10)
    assert g.estimate == pytest.approx(pom[1] - pom[0], abs=1e-12)
    # margins, at(t=(0 1)) subpop(if t==1)  ->  1.399032857066, 1.4381575
    att = _quiet(
        sp.g_computation, df, "y", "t", ["x1", "x2"], estimand="ATT", n_boot=20, seed=1
    )
    pom = att.model_info["potential_outcome_means"]
    assert pom[0] == pytest.approx(1.399032857066, abs=1e-10)
    assert pom[1] == pytest.approx(1.4381575, abs=1e-10)


# --------------------------------------------------------------------- #
#  causal_b:wodtke-zhou C7 -- CDE without the exposure-mediator product
# --------------------------------------------------------------------- #


def test_four_way_without_interaction_cde_is_regression_coefficient():
    df = _med_data()
    r = sp.four_way_decomposition(
        df, "y", "a", "m", covariates=["x"], interaction=False
    )
    # Stata: regress y a m x -> _b[a] .648413265306, _se[a] .191962857598
    assert r.cde == pytest.approx(0.648413265306, abs=1e-10)
    assert r.se["cde"] == pytest.approx(0.191962857598, abs=1e-10)
    # regress m a x: PIE = _b[m] (outcome model) * _b[a] = .464560267643
    assert r.pie == pytest.approx(0.464560267643, abs=1e-10)
    # no product term: the two interaction components are zero
    assert abs(r.int_ref) < 1e-12 and abs(r.int_med) < 1e-12
    assert r.total_effect == pytest.approx(r.cde + r.pie, abs=1e-12)
    assert r.detail["interaction"] is False


def test_four_way_without_interaction_cde_does_not_depend_on_m0():
    df = _med_data()
    a = sp.four_way_decomposition(df, "y", "a", "m", interaction=False, m0=0.0)
    b = sp.four_way_decomposition(df, "y", "a", "m", interaction=False, m0=2.5)
    assert a.cde == pytest.approx(b.cde, abs=1e-12)


# --------------------------------------------------------------------- #
#  finance:zivot C3 / C4 -- nlcom on posted (b, V); invnormal / invt
# --------------------------------------------------------------------- #

_B = pd.Series({"mu": 0.0092, "sigma": 0.1008})
_V = pd.DataFrame(
    np.diag([0.1008**2 / 172, 0.1008**2 / 344]), index=_B.index, columns=_B.index
)


@pytest.mark.parametrize(
    "expr, est, se",
    [
        # Stata: matrix b / V as here; ereturn post b V; nlcom <expr>
        ("mu + sigma*invnormal(0.05)", -0.15660124559671, 0.01178925075058),
        ("mu + sigma*invt(10, 0.05)", -0.17349608117942, 0.01249408442328),
        ("mu + sigma*invchi2(3, 0.95)", 0.79692457264772, 0.04316111252923),
        ("invnormal(mu + 0.5)", 0.02306302451253, 0.01927088874439),
    ],
)
def test_nlcom_posted_estimates_and_inverse_cdfs_match_stata(expr, est, se):
    out = sp.nlcom((_B, _V), expr)
    # 1e-12: Stata prints 14 decimals
    assert out["estimate"] == pytest.approx(est, abs=1e-12)
    assert out["se"] == pytest.approx(se, abs=1e-12)


def test_nlcom_posted_array_covariance_and_errors():
    out = sp.nlcom((dict(_B), _V.to_numpy()), "mu + sigma*invnormal(0.05)")
    assert out["estimate"] == pytest.approx(-0.15660124559671, abs=1e-12)
    with pytest.raises(MethodIncompatibility, match="degrees of freedom"):
        sp.nlcom((_B, _V), "invt(sigma, 0.5)")
    with pytest.raises(MethodIncompatibility, match="2 argument"):
        sp.nlcom((_B, _V), "mu + invt(3)")
    with pytest.raises(MethodIncompatibility, match="1 argument"):
        sp.nlcom((_B, _V), "exp(mu, 2)")
    with pytest.raises(MethodIncompatibility, match="symmetric"):
        sp.nlcom((_B, np.array([[1.0, 0.5], [0.0, 1.0]])), "mu / sigma")
    with pytest.raises(MethodIncompatibility, match="names"):
        sp.nlcom((np.array([1.0, 2.0]), np.eye(2)), "mu")


# --------------------------------------------------------------------- #
#  micro:cameron D1 -- lincom reads a numpy scalar repr
# --------------------------------------------------------------------- #


def test_lincom_reads_numpy_scalar_repr():
    rng = np.random.default_rng(3)
    n = 100
    df = pd.DataFrame(dict(x=rng.normal(size=n), z=rng.normal(size=n)))
    df["y"] = 1 + df.x + 0.5 * df.z + rng.normal(size=n)
    fit = sp.regress("y ~ x + z", df)
    b = fit.params
    a = np.float64(30.0)
    out = sp.lincom(fit, f"x + {a!r}*z")
    assert out["estimate"] == pytest.approx(b["x"] + 30 * b["z"], abs=1e-12)
    out = sp.lincom(fit, f"x - {np.float64(-3.0)!r}*z")
    assert out["estimate"] == pytest.approx(b["x"] + 3 * b["z"], abs=1e-12)
    ref = sp.lincom(fit, "x + 30*z")
    assert sp.lincom(fit, f"x + {a!r}*z")["se"] == pytest.approx(ref["se"], rel=1e-14)


# --------------------------------------------------------------------- #
#  finance:zivot D1 / D2 -- bootstrap indices and bias
# --------------------------------------------------------------------- #

_BOOT_X = [2.1, 3.4, 1.9, 5.6, 4.2, 3.3, 2.8, 6.1]
# R: set.seed(7); b <- boot(x, function(d, i) mean(d[i]), R = 12)
#    boot.array(b, indices = TRUE) - 1
_BOOT_IDX = np.array(
    [
        [1, 7, 6, 1, 2, 1, 2, 5],
        [2, 7, 6, 3, 4, 7, 7, 6],
        [6, 5, 5, 5, 4, 3, 1, 7],
        [3, 6, 7, 7, 7, 4, 6, 3],
        [6, 7, 5, 2, 0, 7, 4, 7],
        [1, 2, 2, 7, 4, 1, 7, 1],
        [6, 1, 4, 3, 5, 6, 5, 1],
        [1, 3, 3, 0, 7, 7, 2, 7],
        [5, 2, 2, 2, 4, 1, 4, 4],
        [7, 3, 5, 5, 6, 5, 0, 5],
        [7, 7, 1, 3, 0, 1, 7, 1],
        [2, 1, 6, 0, 6, 7, 7, 4],
    ]
)


def test_bootstrap_given_indices_reproduces_r_boot():
    df = pd.DataFrame({"x": _BOOT_X})
    r = sp.bootstrap(df, lambda d: d["x"].mean(), indices=_BOOT_IDX)
    # R prints: original 3.675, bias 0.30625, std. error 0.5526666
    # (mean(b$t) - b$t0 = 0.306250000000000, sd(b$t) = 0.552666572997762)
    assert r.n_boot == 12
    assert r.estimate == pytest.approx(3.675, abs=1e-12)
    assert r.bias == pytest.approx(0.30625, abs=1e-12)
    assert r.se == pytest.approx(0.552666572997762, abs=1e-12)
    np.testing.assert_array_equal(r.indices, _BOOT_IDX)
    assert "Bias" in r.summary()


def test_bootstrap_return_indices_round_trip():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"x": rng.normal(size=50)})
    a = sp.bootstrap(df, lambda d: d["x"].mean(), n_boot=100, seed=3)
    b = sp.bootstrap(
        df, lambda d: d["x"].mean(), n_boot=100, seed=3, return_indices=True
    )
    # keeping the indices does not change the draws
    np.testing.assert_array_equal(a.boot_distribution, b.boot_distribution)
    assert a.indices is None and b.indices.shape == (100, 50)
    # each kept row reproduces its replicate
    np.testing.assert_allclose(
        df["x"].to_numpy()[b.indices].mean(axis=1), b.boot_distribution, rtol=1e-12
    )
    c = sp.bootstrap(df, lambda d: d["x"].mean(), indices=b.indices)
    np.testing.assert_array_equal(c.boot_distribution, b.boot_distribution)
    # vector statistic: the indices go into model_info
    v = sp.bootstrap(
        df,
        lambda d: np.array([d["x"].mean(), d["x"].std()]),
        indices=b.indices,
    )
    assert v.model_info["indices"].shape == (100, 50)


def test_bootstrap_indices_validated():
    df = pd.DataFrame({"x": _BOOT_X, "g": [0, 0, 1, 1, 2, 2, 3, 3]})
    with pytest.raises(MethodIncompatibility, match="0-based"):
        sp.bootstrap(df, lambda d: d["x"].mean(), indices=_BOOT_IDX + 1)
    with pytest.raises(MethodIncompatibility, match="columns"):
        sp.bootstrap(df, lambda d: d["x"].mean(), indices=_BOOT_IDX[:, :5])
    with pytest.raises(MethodIncompatibility, match="group"):
        sp.bootstrap(df, lambda d: d["x"].mean(), cluster="g", return_indices=True)


# --------------------------------------------------------------------- #
#  causal_b:tlverse A1 -- lmtp with a classifier outcome learner
# --------------------------------------------------------------------- #


def _lmtp_data(n=400, seed=11):
    rng = np.random.default_rng(seed)
    w1 = rng.normal(size=n)
    w2 = rng.binomial(1, 0.5, n).astype(float)
    a = 1 + 0.5 * w1 + 0.5 * w2 + rng.normal(size=n)
    p = 1 / (1 + np.exp(-(-0.5 + 0.6 * a - 0.4 * w1 + 0.3 * w2)))
    yv = rng.binomial(1, p).astype(float)
    return pd.DataFrame({"Y": yv, "A": a, "W1": w1, "W2": w2})


def test_lmtp_logistic_classifier_outcome_learner_matches_default():
    from sklearn.linear_model import LogisticRegression

    df = _lmtp_data()
    glm = LogisticRegression(C=1e10, tol=1e-12, max_iter=10000)
    for dl in (-1.0, 0.5):
        a = sp.lmtp(df, "Y", ["A"], shift=dl, baseline=["W1", "W2"])
        b = sp.lmtp(
            df,
            "Y",
            ["A"],
            shift=dl,
            baseline=["W1", "W2"],
            outcome_learner=glm,
            ratio_learner=glm,
        )
        # the same logistic models fitted by two optimisers (lbfgs vs
        # Newton): equal up to the optimiser's tolerance. Through 1.47.0
        # the classifier's predict() gave class labels and psi 1.0 / 0.0.
        assert b.estimate == pytest.approx(a.estimate, abs=1e-4)
        assert 0.05 < b.estimate < 0.95


def test_lmtp_refuses_classifier_for_continuous_pseudo_outcomes():
    from sklearn.linear_model import LogisticRegression

    df = _lmtp_data()
    df["A2"] = df["A"] + np.random.default_rng(2).normal(size=len(df))
    with pytest.raises(MethodIncompatibility, match="classifier"):
        sp.lmtp(
            df,
            "Y",
            ["A", "A2"],
            shift=0.5,
            baseline=["W1", "W2"],
            outcome_learner=LogisticRegression(),
        )


# --------------------------------------------------------------------- #
#  causal_b:tlverse C6 -- super_learner fold_indices / meta
# --------------------------------------------------------------------- #


class _FirstColumnOLS:
    """Least squares on the first feature (R: SL.first <- lm(Y ~ x1))."""

    def get_params(self, deep=True):
        return {}

    def set_params(self, **params):
        return self

    def fit(self, X, y):
        from sklearn.linear_model import LinearRegression

        self.m = LinearRegression().fit(X[:, :1], y)
        return self

    def predict(self, X):
        return self.m.predict(X[:, :1])


def _sl_data():
    rng = np.random.default_rng(55)
    n = 40
    x1 = np.round(rng.normal(size=n), 4)
    x2 = np.round(rng.normal(size=n), 4)
    y = np.round(1 + 0.8 * x1 + 0.3 * x1**2 + rng.normal(size=n), 4)
    return np.column_stack([x1, x2]), y, np.arange(n) % 4


def _sl_library():
    from sklearn.dummy import DummyRegressor
    from sklearn.linear_model import LinearRegression

    return [LinearRegression(), DummyRegressor(), _FirstColumnOLS()]


# R SuperLearner 2.0-40: SuperLearner(y, X, SL.library = c("SL.lm",
# "SL.mean", "SL.first"), method = m, cvControl = list(V = 4, validRows =
# lapply(0:3, function(k) which(fold == k))))
_R_RISK = [1.8009466573, 2.5542032272, 1.7741448394]
_R_NNLS = [0.2826222711, 0.0, 0.7173777289]
_R_CCLS = [0.2954883502, 0.0128256884, 0.6916859614]


def test_super_learner_user_folds_and_meta_match_r():
    X, y, folds = _sl_data()
    nnls = sp.super_learner(
        X, y, library=_sl_library(), fold_indices=folds, meta="nnls"
    )
    np.testing.assert_allclose(nnls.cv_risks_, _R_RISK, atol=1e-9)
    # nnls is exact (Lawson-Hanson in both)
    np.testing.assert_allclose(nnls.weights_, _R_NNLS, atol=1e-9)
    ccls = sp.super_learner(X, y, library=_sl_library(), fold_indices=folds)
    # SLSQP against quadprog: agree to the solver tolerance
    np.testing.assert_allclose(ccls.weights_, _R_CCLS, atol=1e-5)
    disc = sp.super_learner(
        X, y, library=_sl_library(), fold_indices=folds, meta="discrete"
    )
    # discrete SL: all weight on the smallest CV risk (SL.first)
    np.testing.assert_array_equal(disc.weights_, [0.0, 0.0, 1.0])
    np.testing.assert_array_equal(disc.fold_ids_, folds)


def test_super_learner_fold_and_meta_validation():
    X, y, folds = _sl_data()
    with pytest.raises(MethodIncompatibility, match="meta"):
        sp.super_learner(X, y, library=_sl_library(), meta="ridge")
    with pytest.raises(MethodIncompatibility, match="entries"):
        sp.super_learner(X, y, library=_sl_library(), fold_indices=folds[:10])
    with pytest.raises(MethodIncompatibility, match="single fold"):
        sp.super_learner(X, y, library=_sl_library(), fold_indices=np.zeros(40))


# --------------------------------------------------------------------- #
#  mlbayes:molak C1 -- front door with a continuous treatment
# --------------------------------------------------------------------- #


def _fd_data():
    rng = np.random.default_rng(99)
    n = 60
    u = rng.normal(size=n)
    d = np.round(u + rng.normal(size=n), 4)
    m = np.round(0.8 * d + rng.normal(size=n), 4)
    x = np.round(rng.normal(size=n), 4)
    y = np.round(1.5 * m + u + 0.3 * x + rng.normal(size=n), 4)
    return pd.DataFrame(dict(y=y, d=d, m=m, x=x))


def test_front_door_continuous_treatment_two_stage_matches_stata():
    df = _fd_data()
    # Stata: regress m d; scalar b = _b[d]; regress y m d; di b*_b[m]
    r = _quiet(sp.front_door, df, "y", "d", "m", n_boot=50, seed=1)
    assert r.estimate == pytest.approx(1.08367133974117, abs=1e-12)
    assert r.model_info["treatment_type"] == "continuous"
    assert np.isfinite(r.se) and r.se > 0
    # with covariate x in both regressions: 1.10035172312297
    rx = _quiet(sp.front_door, df, "y", "d", "m", covariates=["x"], n_boot=50, seed=1)
    assert rx.estimate == pytest.approx(1.10035172312297, abs=1e-12)


def test_front_door_constant_treatment_refused():
    df = _fd_data().assign(d=3.0)
    with pytest.raises(IdentificationFailure):
        sp.front_door(df, "y", "d", "m", n_boot=10, seed=0)


# --------------------------------------------------------------------- #
#  causal_a:guo-fraser C7 -- mi_estimate on imputations made elsewhere
# --------------------------------------------------------------------- #


def _mi_frames():
    rng = np.random.default_rng(31)
    n = 30
    x1 = np.round(rng.normal(size=n), 3)
    x2 = np.round(0.5 * x1 + rng.normal(size=n), 3)
    y = np.round(1 + x1 + x2 + rng.normal(size=n), 3)
    miss = np.zeros(n, bool)
    miss[[2, 5, 9, 14, 20, 27]] = True
    orig = pd.DataFrame(
        dict(id=np.arange(n), y=y, x1=x1, x2=np.where(miss, np.nan, x2))
    )
    frames = []
    for _ in range(3):
        f = orig.copy()
        f.loc[miss, "x2"] = np.round(
            x1[miss] * 0.5 + rng.normal(size=int(miss.sum())), 3
        )
        frames.append(f)
    return orig, frames


def test_mi_estimate_external_imputations_match_stata_mi_estimate():
    orig, frames = _mi_frames()
    # Stata: mi import flong, m(mnum) id(id) imputed(x2); mi estimate:
    # regress y x1 x2 -> e(b_mi), sqrt(diag(e(V_mi))), e(df_mi)
    ref_b = [0.924870113013, 1.268393929451, 0.512165194891]
    ref_se = [0.172494898608, 0.215525754197, 0.239163832404]
    ref_df = [24.3945690413, 24.3375098180, 9.6644255216]
    r = sp.mi_estimate(frames, sp.regress, formula="y ~ x1 + x2")
    np.testing.assert_allclose(r["params"], ref_b, atol=1e-10)
    np.testing.assert_allclose(r["se"], ref_se, atol=1e-10)
    np.testing.assert_allclose(r["df"], ref_df, atol=1e-8)
    assert r["n_imputations"] == 3
    # the same imputations stacked long (m = 0 is the original data)
    long = pd.concat(
        [orig.assign(_mi_m=0)] + [f.assign(_mi_m=k) for k, f in enumerate(frames, 1)],
        ignore_index=True,
    )
    r2 = sp.mi_estimate(long, sp.regress, formula="y ~ x1 + x2")
    np.testing.assert_allclose(r2["params"], r["params"], rtol=1e-14)
    r3 = sp.mi_estimate(
        long.rename(columns={"_mi_m": "imp"}),
        sp.regress,
        formula="y ~ x1 + x2",
        m_col="imp",
    )
    np.testing.assert_allclose(r3["se"], r["se"], rtol=1e-14)


def test_mi_estimate_external_imputations_validated():
    _, frames = _mi_frames()
    with pytest.raises(DataInsufficient):
        sp.mi_estimate(frames[:1], sp.regress, formula="y ~ x1 + x2")
    with pytest.raises(MethodIncompatibility, match="DataFrames"):
        sp.mi_estimate([frames[0], "x"], sp.regress, formula="y ~ x1 + x2")
    with pytest.raises(MethodIncompatibility, match="_mi_m"):
        sp.mi_estimate(frames[0], sp.regress, formula="y ~ x1 + x2")
