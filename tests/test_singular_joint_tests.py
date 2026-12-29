"""Joint Wald tests whose covariance is singular.

The comparison with Stata is in
``reference_parity/test_singular_joint_tests_Stata_parity.py``. Here are the
algebra of the shared rule (``core/_joint_wald.py``) and the estimators whose
joint test has no counterpart in Stata or R.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.core._joint_wald import is_singular
from statspai.core._joint_wald import testable_restrictions as kept_restrictions
from statspai.core._joint_wald import wald_or_drop, wald_or_nan
from statspai.exceptions import (
    ConvergenceFailure,
    DataInsufficient,
    NumericalInstability,
)
from statspai.fast.inference import boottest_wald

FIX = Path(__file__).parent / "reference_parity" / "_fixtures"
XS = ["x1", "x2", "x3", "x4", "x5"]


@pytest.fixture()
def wald_data():
    return pd.read_csv(FIX / "singular_joint_tests_wald.csv")


@pytest.fixture()
def did_data():
    df = pd.read_csv(FIX / "singular_joint_tests_did.csv")
    df["first"] = df["cohort"].where(df["cohort"] > 0)
    return df


def _low_rank(q, r, seed=0):
    A = np.random.default_rng(seed).normal(size=(q, r))
    return A @ A.T, A


# ---------------------------------------------------------------- the rule


@pytest.mark.parametrize("q", [1, 3, 8])
def test_full_rank_is_the_textbook_form(q):
    V, _ = _low_rank(q, q + 4, seed=q)
    d = np.arange(1.0, q + 1)
    want = d @ np.linalg.inv(V) @ d
    got = wald_or_drop(d, V, "test")
    assert (got.df, got.dropped) == (q, [])
    np.testing.assert_allclose(got.statistic, want, rtol=1e-10)
    np.testing.assert_allclose(wald_or_nan(d, V), want, rtol=1e-10)
    assert not is_singular(V)


@pytest.mark.parametrize("q, r", [(2, 1), (5, 3), (9, 4)])
def test_consistent_restrictions_do_not_depend_on_the_choice(q, r):
    """For d = A c the statistic is c'c whichever r of the q are kept."""
    V, A = _low_rank(q, r, seed=q)
    c = np.linspace(1.0, 2.0, r)
    with pytest.warns(RuntimeWarning, match=f"supports {r} of them"):
        got = wald_or_drop(A @ c, V, "test")
    assert got.df == r and len(got.dropped) == q - r
    np.testing.assert_allclose(got.statistic, c @ c, rtol=1e-8)


def test_of_equal_variances_the_first_stays():
    """b1 + b2 = 1 makes the variances equal; the choice must not be rounding."""
    V = np.array([[1.0, -1.0], [-1.0, 1.0 + 4e-16]])
    got = wald_or_drop(np.array([3.0, -2.0]), V, "", warn=False)
    assert got == (9.0, 1, [2])


def test_the_order_of_the_restrictions_does_not_matter():
    V, _ = _low_rank(6, 3)
    d = np.random.default_rng(1).normal(size=6)
    first = wald_or_drop(d, V, "", warn=False)
    at = np.array([4, 0, 5, 2, 1, 3])
    again = wald_or_drop(d[at], V[np.ix_(at, at)], "", warn=False)
    np.testing.assert_allclose(again.statistic, first.statistic, rtol=1e-9)
    assert {at[i - 1] + 1 for i in again.dropped} == set(first.dropped)


def test_the_units_of_the_data_do_not_matter():
    V, _ = _low_rank(6, 3)
    d = np.random.default_rng(1).normal(size=6)
    want = wald_or_drop(d, V, "", warn=False)
    for s in (1e-9, 1e9):
        got = wald_or_drop(d * s, V * s**2, "", warn=False)
        assert got.dropped == want.dropped
        np.testing.assert_allclose(got.statistic, want.statistic, rtol=1e-9)


def test_a_restriction_without_variance_is_left_out():
    V = np.diag([2.0, 0.0, 0.5])
    got = wald_or_drop(np.array([2.0, 7.0, 1.0]), V, "", warn=False)
    assert got == (4.0, 2, [2])
    assert is_singular(V)


def test_a_calendar_year_up_to_the_cube_is_testable():
    """Nearly collinear terms keep a share of 2e-11 of their variance."""
    year = np.arange(1980.0, 2021.0)
    X = np.column_stack([np.ones_like(year), year, year**2, year**3])
    s = np.abs(X).max(axis=0)
    Q, R = np.linalg.qr(X / s)
    half = np.linalg.solve(R, np.eye(4)) / s[:, None]
    assert kept_restrictions((half @ half.T)[1:, 1:]) == [0, 1, 2]


def test_a_missing_covariance_gives_a_missing_statistic():
    V = np.eye(2)
    V[0, 0] = np.nan
    assert np.isnan(wald_or_drop(np.ones(2), V, "test").statistic)
    assert np.isnan(wald_or_nan(np.ones(2), V))


def test_no_variance_at_all_tests_nothing():
    with pytest.warns(RuntimeWarning, match="None can be tested"):
        got = wald_or_drop(np.ones(2), np.zeros((2, 2)), "test")
    assert np.isnan(got.statistic) and got.df == 0


def test_the_blank_statistic_is_explained():
    V, _ = _low_rank(4, 2)
    with pytest.warns(RuntimeWarning, match="the F is not reported"):
        assert np.isnan(wald_or_nan(np.ones(4), V, "the F"))


# ---------------------------------------------- estimators, few clusters


def _first_stage(df, cluster="g"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.ivreg("y ~ x1 + (d ~ z1+z2+z3+z4+z5)", df, cluster=cluster)
    s = r.model_info["first_stage"][0]
    return np.array([s["f_statistic"], *s["f_df"], s["f_pvalue"]])


def test_shuffled_rows_string_ids_and_missing_rows(wald_data):
    want = _first_stage(wald_data)
    mixed = wald_data.sample(frac=1.0, random_state=3)
    mixed["g"] = "region " + mixed["g"].astype(str)
    np.testing.assert_allclose(_first_stage(mixed), want, rtol=1e-9)

    holes = wald_data.copy()
    holes.loc[[5, 77, 200], "z2"] = np.nan
    np.testing.assert_allclose(
        _first_stage(holes), _first_stage(holes.dropna(subset=["z2"])), rtol=1e-12
    )


def test_first_stage_says_what_it_tests(wald_data):
    with pytest.warns(RuntimeWarning, match=r"first.stage.*supports 3 of them"):
        sp.ivreg("y ~ x1 + (d ~ z1+z2+z3+z4+z5)", wald_data, cluster="g")


def test_statistics_left_blank_are_explained(wald_data):
    Z = ["z1", "z2", "z3", "z4", "z5"]
    with pytest.warns(RuntimeWarning, match="the AR F .*is not reported"):
        r = sp.anderson_rubin_test(wald_data, "y", "d", Z, ["x1"], cluster="g")
    assert np.isnan(r["ar_stat"]) and np.isnan(r["ar_pvalue"])
    # with two endogenous regressors ivreg2's value depends on the order in
    # which the instruments are written (14.8, 14.1 or 29.1 here)
    with pytest.warns(RuntimeWarning, match="rk Wald statistic is not reported"):
        k = sp.iv.kleibergen_paap_rk(
            wald_data[["d", "d2"]],
            wald_data[Z],
            wald_data[["x1"]],
            cov_type="cluster",
            cluster=wald_data["g"],
        )
    assert np.isnan(k.rk_f)
    # the LM form is the number of clusters
    assert k.rk_lm == pytest.approx(4.0, rel=1e-9)


def test_a_variance_of_rounding_error_is_none():
    """1e-31 next to an estimate of 7 is zero; next to 1e-15 it is not."""
    V = np.diag([2.0, 1e-31, 0.5])
    got = wald_or_drop(np.array([2.0, 7.0, 1.0]), V, "", warn=False)
    assert got == (4.0, 2, [2])
    assert np.isnan(wald_or_nan(np.array([2.0, 7.0, 1.0]), V))
    small = wald_or_drop(np.array([2.0, 2e-15, 1.0]), V, "", warn=False)
    np.testing.assert_allclose(small.statistic, 2.0 + 4e-30 / 1e-31 + 2.0)
    # the same in other units
    d, s = np.array([2.0, 7.0, 1.0]), np.array([1e-9, 1e-12, 1e9])
    again = wald_or_drop(d * s, V * np.outer(s, s), "", warn=False)
    assert again.dropped == [2]
    np.testing.assert_allclose(again.statistic, 4.0, rtol=1e-12)


def test_effects_in_one_unit_share_one_rounding_error():
    """An error of 1e-17 is 4e-11 of a variance of 4e-7, but next to none of
    the largest one, whose rounding it is."""
    a = np.array([1.0, 0.5, 6e-4])
    V = np.outer(a, a) + np.diag([0.0, 0.2, 1.5e-17])
    d = np.array([0.5, 0.4, 1.8])
    assert wald_or_drop(d, V, "", warn=False).df == 3
    got = wald_or_drop(d, V, "", warn=False, same_unit=True)
    assert (got.df, got.dropped) == (2, [3])


def test_dummies_of_the_clusters_leave_no_efficient_weight(wald_data):
    """The moments of a cluster's dummy add up to zero in every cluster."""
    df = wald_data
    G = pd.get_dummies(df["g"]).to_numpy(float)
    Z = np.column_stack([G, df[["z1", "z2"]]])
    X = np.column_stack([G, df["d"]])
    y = df["y"].to_numpy()
    # least squares starts from residuals that sum to zero by cluster
    with pytest.raises(DataInsufficient, match="too little to weight"):
        sp.gmm(
            lambda b, _: Z * (y - X @ b)[:, None],
            np.zeros(5),
            W=np.linalg.inv(Z.T @ Z / len(df)),
            vcov="cluster",
            cluster=df["g"].to_numpy(),
        )


def test_npiv_cf_exogeneity_counts_what_the_clusters_allow(wald_data):
    def fit(cluster):
        return sp.npiv_cf(
            wald_data, "y", "d", ["z1", "z2"], cluster=cluster, k_g=3, k_v=6
        ).exogeneity

    with pytest.warns(RuntimeWarning, match="npiv_cf.*supports [1-4] of them"):
        few = fit("g")
    assert 1 <= few["df"] <= 4
    many = fit("id")
    assert many["df"] == 6
    from scipy import stats

    for e in (few, many):
        assert e["pvalue"] == pytest.approx(stats.chi2.sf(e["statistic"], e["df"]))


def _ivpoisson_without_a_root(seed):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({f"z{j}": rng.normal(size=300) for j in range(5)})
    df["g"] = np.arange(300) % 3
    df["x"] = rng.normal(size=300)
    df["d"] = 0.5 * df["z0"] + 0.4 * df["z1"] + rng.normal(size=300)
    shock = 0.3 * rng.normal(size=3)[df["g"]]
    df["y"] = rng.poisson(np.exp(0.2 + 0.3 * df["d"] + 0.2 * df["x"] + shock))
    return df


def test_ivpoisson_without_a_solution_says_so():
    """Three clusters weight three moments for three parameters. When those
    have no common root, the derivative is singular where the search ends."""
    outcomes = []
    for seed in range(15):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                r = sp.ivpoisson(
                    _ivpoisson_without_a_root(seed),
                    "y",
                    ["x"],
                    "d",
                    [f"z{j}" for j in range(5)],
                    vce="cluster",
                    cluster="g",
                )
            except ConvergenceFailure as exc:
                assert exc.recovery_hint or "criterion" in str(exc)
                outcomes.append("refused")
            else:
                # exactly identified by the three moments: they are zero
                assert r.model_info["j_df"] == 0
                outcomes.append("solved")
    assert {"refused", "solved"} == set(outcomes)


def test_feols_first_stage_does_not_depend_on_instrument_order(wald_data):
    def f(z):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = sp.feols(f"y ~ x1 | id | d ~ {z}", wald_data, vcov={"CRV1": "g"})
        return r.model_info["first_stage_f"]

    assert f("z1+z2+z3+z4+z5") == pytest.approx(f("z4+z2+z5+z1+z3"), rel=1e-8)


def test_joint_bootstrap_with_all_sign_flips(wald_data):
    X = np.column_stack([np.ones(len(wald_data)), wald_data[XS]])
    with pytest.warns(RuntimeWarning, match="supports 3 of them"):
        r = boottest_wald(
            X,
            wald_data["y"].to_numpy(),
            wald_data["g"].to_numpy(),
            np.eye(6)[1:],
            B=99,
            seed=1,
        )
    stata = pd.read_csv(
        FIX / "singular_joint_tests_Stata.csv",
        index_col="case",
        na_values=["."],
        skipinitialspace=True,
    ).loc["boottest_g"]
    # boottest divides by all five restrictions
    assert r.wald_obs / 5 == pytest.approx(stata["statistic"], rel=1e-9)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.regress("y ~ " + "+".join(XS), wald_data, cluster="g")
        w = sp.wild_cluster_boot(fit, wald_data, "g", variable=XS, n_boot=999)
    assert w["statistic"] == pytest.approx(stata["statistic"], rel=1e-9)
    assert w["p_boot"] == pytest.approx(stata["p"], abs=1e-12)


def test_harvest_with_fewer_units_than_leads(did_data):
    # two treated and two untreated units: each pair's demeaned influence
    # functions are one direction, so two of the four leads can be tested
    few = did_data[did_data["id"].isin([1, 6, 4, 5])]
    with pytest.warns(RuntimeWarning, match="harvest.*supports 2 of them"):
        t = sp.harvest_did(
            few,
            unit="id",
            time="t",
            outcome="y",
            cohort="first",
            weighting="equal",
            horizons=[-6, -5, -4, -3, -2, 0, 1],
        ).model_info["pretrend_test"]
    assert t["df"] == 2
    assert 0 <= t["statistic"] < 1e3


def test_tmle_arms_with_fewer_clusters_than_contrasts(wald_data):
    from sklearn.linear_model import LinearRegression, LogisticRegression

    with pytest.warns(RuntimeWarning, match="sp.tmle: the joint test"):
        t = sp.tmle(
            wald_data,
            "y",
            "trt",
            ["x1"],
            outcome_library=[LinearRegression()],
            propensity_library=[LogisticRegression()],
            n_folds=2,
            cluster="g",
            random_state=0,
            estimand="TSM",
        ).model_info["joint_test"]
    # six arms, four clusters whose influence functions add up to zero
    assert t["df"] == 3
    assert 0 <= t["chi2"] < 1e6


# ------------------------------------------------------- no test, no number


def test_methods_that_need_the_inverse_refuse(wald_data, did_data):
    with pytest.raises(DataInsufficient, match="singular"):
        sp.cnsreg(
            "y ~ " + "+".join(XS),
            wald_data,
            [f"{x}=0" for x in XS[:4]],
            vce="cluster",
            cluster="g",
            method="emd",
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        es = sp.event_study(
            did_data,
            y="y",
            treat_time="first",
            time="t",
            unit="id",
            window=(-7, 3),
            cluster="state",
        )
        xt = sp.xtevent(
            did_data, y="y", policy="D", panel="id", time="t", window=3, cluster="state"
        )
    with pytest.raises(NumericalInstability, match="singular"):
        sp.pretrends_power(es)
    # Stata's xteventplot goes on with a pseudo-inverse; so do we, with a warning
    with pytest.warns(RuntimeWarning, match="xtevent_smpath.*singular"):
        sp.xtevent_smpath(xt)


def _iv_moments(df):
    Z = np.column_stack([df[["x1", "z1", "z2", "z3", "z4", "z5"]], np.ones(len(df))])
    X = np.column_stack([np.ones(len(df)), df["x1"], df["d"]])
    y = df["y"].to_numpy()
    return lambda b, _: Z * (y - X @ b)[:, None]


@pytest.mark.parametrize("method", ["iterative", "cue"])
def test_gmm_iteration_refuses_a_moving_subset(wald_data, method):
    with pytest.raises(DataInsufficient, match="no fixed point"):
        sp.gmm(
            _iv_moments(wald_data),
            np.zeros(3),
            vcov="cluster",
            cluster=wald_data["g"].to_numpy(),
            method=method,
        )


def test_igmm_ivpoisson_refuses_a_moving_subset(wald_data):
    with pytest.raises(DataInsufficient, match="no fixed point"):
        sp.ivpoisson(
            wald_data,
            "yc",
            ["x1"],
            "d",
            ["z1", "z2", "z3", "z4", "z5"],
            vce="cluster",
            cluster="g",
            method="igmm",
        )


def test_gmm_refuses_fewer_usable_moments_than_parameters(wald_data):
    df = wald_data
    Z = np.column_stack([df[XS], df[["z1", "z2"]], np.ones(len(df))])
    X = np.column_stack([df[XS], df["d"], np.ones(len(df))])
    y = df["y"].to_numpy()
    with pytest.raises(DataInsufficient, match="rank 4"):
        sp.gmm(
            lambda b, _: Z * (y - X @ b)[:, None],
            np.zeros(7),
            vcov="cluster",
            cluster=df["g"].to_numpy(),
        )


def test_exactly_identified_gmm_does_not_need_the_weight(wald_data):
    """Six moments, six parameters, four clusters: still least squares."""
    df = wald_data
    X = np.column_stack([df[XS], np.ones(len(df))])
    y = df["y"].to_numpy()
    r = sp.gmm(
        lambda b, _: X * (y - X @ b)[:, None],
        np.zeros(6),
        vcov="cluster",
        cluster=df["g"].to_numpy(),
    )
    want = np.linalg.lstsq(X, y, rcond=None)[0]
    np.testing.assert_allclose(r.params, want, rtol=1e-8)
    e = X * (y - X @ want)[:, None]
    sums = np.array([e[df["g"] == g].sum(axis=0) for g in range(1, 5)])
    B = np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(B @ sums.T @ sums @ B))
    np.testing.assert_allclose(r.std_errors, se, rtol=1e-7)


def test_c_statistic_is_blank_and_explained(wald_data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.ivreg("y ~ x1 + (d ~ z1+z2+z3+z4+z5)", wald_data, cluster="g")
    with pytest.warns(RuntimeWarning, match="c_statistic is not reported"):
        r = sp.iv.c_statistic(fit, "z5", data=wald_data)
    assert np.isnan(r["statistic"]) and np.isnan(r["pvalue"]) and not r["reject"]


def test_pretrend_equivalence_refuses_a_singular_covariance():
    from statspai.did._equivalence import pretrend_equivalence

    V, _ = _low_rank(5, 3)
    with pytest.raises(DataInsufficient, match="singular"):
        pretrend_equivalence(np.ones(5), V, 20)


def test_htz_refuses_a_singular_covariance(wald_data):
    from statspai.fast.inference import cluster_wald_htz

    X = np.column_stack([np.ones(len(wald_data)), wald_data[XS]])
    y = wald_data["y"].to_numpy()
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    R = np.zeros((2, 6))
    R[0, 1] = 1.0
    R[1, 1] = 2.0  # the same restriction twice
    with pytest.raises((NumericalInstability, ValueError)):
        cluster_wald_htz(X, y - X @ b, wald_data["g"].to_numpy(), R=R, beta=b)
