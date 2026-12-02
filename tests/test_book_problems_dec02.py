"""Fixes from the textbook-replication reports of 2026-11-29.

Each test pins a number from Stata 18 MP, an identity, or a refusal; the
report each item comes from is named in the test's docstring.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp


@pytest.fixture()
def collinear_panel():
    rng = np.random.default_rng(0)
    d = pd.DataFrame(
        {
            "id": np.repeat(np.arange(20), 5),
            "year": np.tile(np.arange(5), 20),
            "x": rng.normal(size=100),
        }
    )
    d["x2"] = 2 * d.x
    d["y"] = d.x + rng.normal(size=100)
    return d


# --------------------------------------------------- Wooldridge / Mixtape
def test_feols_records_the_collinear_column_it_drops(collinear_panel):
    """C16. Stata: reghdfe y x x2, a(id) -> x = 1.0164081685691002
    (SE 0.11272639608779988), x2 omitted."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.feols("y ~ x + x2 | id", data=collinear_panel)
    assert r.model_info["omitted"] == ["x2"]
    assert r.params["x"] == pytest.approx(1.0164081685691002, rel=1e-9)
    assert r.std_errors["x"] == pytest.approx(0.11272639608779988, rel=1e-8)


def test_panel_hdfe_translates_robust(collinear_panel):
    """C13. robust=True under method='hdfe' is the HC1 of sp.feols."""
    kw = dict(entity="id", time="year", method="hdfe")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = sp.panel(collinear_panel, "y ~ x", robust=True, **kw)
        ref = sp.feols("y ~ x | id + year", data=collinear_panel, vcov="hetero")
        plain = sp.panel(collinear_panel, "y ~ x", **kw)
        off = sp.panel(collinear_panel, "y ~ x", robust="nonrobust", **kw)
    assert got.std_errors["x"] == pytest.approx(ref.std_errors["x"], rel=1e-10)
    assert off.std_errors["x"] == plain.std_errors["x"]
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="not both"):
        sp.panel(collinear_panel, "y ~ x", robust=True, vce="hc0", **kw)


def test_ksmirnov_exact_matches_stata():
    """C15. Mixtape ks.do shape: 20 against 20 with D = 0.45. Stata 18
    ``ksmirnov y, by(g) exact``: r(p) = 0.0348445650069707,
    r(p_exact) = 0.0335416594061412."""
    y = np.r_[np.arange(20.0), np.arange(8, 19) + 0.5, 50 + np.arange(9)]
    d = pd.DataFrame({"y": y, "g": [0] * 20 + [1] * 20})
    asym = sp.ksmirnov(d, "y", by="g")
    exact = sp.ksmirnov(d, "y", by="g", exact=True)
    assert asym.statistic == pytest.approx(0.45)
    assert asym.pvalue == pytest.approx(0.0348445650069707, rel=1e-9)
    assert exact.pvalue == pytest.approx(0.0335416594061412, rel=1e-9)
    assert exact.estimates["p_asymptotic"] == asym.pvalue
    assert exact.table.loc["combined", "p_exact"] == exact.pvalue


def test_bacon_by_type_is_the_summary_table():
    """C14. ``b['by_type']`` is the table ``b['summary']`` holds, under a
    key that is not also a method name."""
    df = sp.dgp_did(n_units=60, n_periods=6, staggered=True, seed=1)
    b = sp.bacon_decomposition(df, y="y", treat="treated", time="time", id="unit")
    pd.testing.assert_frame_equal(b["by_type"], b["summary"])
    assert float((b["by_type"]["weight"]).sum()) == pytest.approx(1.0)
    text = b.summary()
    assert "\nsummary:" in text and "\nby_type:" not in text


# ------------------------------------------------- Hernan & Robins, What If
def _confounded(seed=3, n=1500):
    rng = np.random.default_rng(seed)
    age = rng.normal(40, 10, n)
    si = rng.normal(20, 8, n)
    edu = rng.integers(1, 5, n)
    p = 1 / (1 + np.exp(-(-0.5 + 0.02 * (age - 40) + 0.03 * (si - 20))))
    d = rng.binomial(1, p)
    y = 2 + 3 * d + 0.1 * d * si + 0.05 * age * edu + rng.normal(size=n)
    return pd.DataFrame(dict(y=y, d=d, age=age, si=si, edu=edu))


def _ols(df, columns):
    X = np.column_stack([np.ones(len(df))] + [np.asarray(c, float) for c in columns])
    return np.linalg.lstsq(X, df["y"].to_numpy(), rcond=None)[0]


def test_g_computation_treatment_interaction_follows_the_treatment():
    """B4 (Program 13.3, ``qsmk#c.smokeintensity``). With a linear outcome
    model the standardised difference is b_d + b_{d:si} * mean(si), over
    everyone for the ATE and over the treated for the ATT."""
    df = _confounded()
    b = _ols(df, [df.d, df.age, df.age**2, df.si, df.d * df.si])
    kw = dict(y="y", treat="d", n_boot=5, seed=0)
    cov = ["age", "I(age**2)", "si", "d:si"]
    ate = sp.g_computation(df, covariates=cov, **kw)
    att = sp.g_computation(df, covariates=cov, estimand="ATT", **kw)
    assert ate.estimate == pytest.approx(b[1] + b[5] * df.si.mean(), rel=1e-9)
    assert att.estimate == pytest.approx(
        b[1] + b[5] * df.si[df.d == 1].mean(), rel=1e-9
    )
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="by_arm"):
        sp.g_computation(df, covariates=cov, by_arm=True, **kw)


def test_covariate_lists_take_formula_terms():
    """B6. ``I(age**2)`` and ``age:si`` in ``covariates=`` are the columns
    built by hand; a categorical factor is coded as patsy codes it."""
    df = _confounded()
    hand = df.assign(age2=df.age**2, age_si=df.age * df.si)
    a = sp.ipw(
        df,
        y="y",
        treat="d",
        covariates=["age", "I(age**2)", "age:si"],
        se_method="sandwich",
    )
    b = sp.ipw(
        hand,
        y="y",
        treat="d",
        covariates=["age", "age2", "age_si"],
        se_method="sandwich",
    )
    assert a.estimate == pytest.approx(b.estimate, rel=1e-12)
    assert a.se == pytest.approx(b.se, rel=1e-12)
    # one slope of age per level of edu (no 'age' term): 4 columns
    dummies = [(df.edu == k) * df.age for k in (1, 2, 3, 4)]
    truth = _ols(df, [df.d, df.si, *dummies])[1]
    got = sp.g_computation(
        df, y="y", treat="d", covariates=["si", "C(edu):age"], n_boot=5, seed=0
    )
    assert got.estimate == pytest.approx(truth, rel=1e-9)
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="treatment"):
        sp.ipw(df, y="y", treat="d", covariates=["age", "d:si"])


def test_g_estimation_weights_and_effect_modifiers_solve_the_closed_form():
    """B1 (Programs 14.2-14.3). psi solves sum w (A - p)(Y - psi A) = 0 and,
    with a modifier V, the two-equation system in (psi_0, psi_1). On NHEFS
    the same code gives the book's 3.4459 and 2.859 + 0.030 V."""
    df = _confounded()
    rng = np.random.default_rng(0)
    df["w"] = rng.uniform(0.5, 2.0, len(df))
    kw = dict(
        y="y",
        treatments=["d"],
        covariates_by_stage=[[]],
        propensity_covariates=[["age", "si"]],
        n_bootstrap=5,
        weights="w",
    )
    X = np.column_stack([np.ones(len(df)), df.age, df.si])
    beta = np.zeros(3)
    a, w, y, v = (df[c].to_numpy(float) for c in ("d", "w", "y", "si"))
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ beta))
        beta += np.linalg.solve(
            (X * (w * p * (1 - p))[:, None]).T @ X, X.T @ (w * (a - p))
        )
    dw = w * (a - 1 / (1 + np.exp(-X @ beta)))
    one = sp.g_estimation(df, **kw)
    assert one.estimate == pytest.approx((dw * y).sum() / (dw * a).sum(), rel=1e-8)
    lhs = np.array(
        [
            [(a * dw).sum(), (a * v * dw).sum()],
            [(a * v * dw).sum(), (a * v * v * dw).sum()],
        ]
    )
    psi = np.linalg.solve(lhs, [(y * dw).sum(), (y * v * dw).sum()])
    two = sp.g_estimation(df, effect_modifiers=[["si"]], **kw)
    coefs = two.model_info["blip_coefficients"][0]
    assert coefs["d"] == pytest.approx(psi[0], rel=1e-7)
    assert coefs["d:si"] == pytest.approx(psi[1], rel=1e-7)
    assert two.estimate == pytest.approx(
        psi[0] + psi[1] * np.average(v, weights=w), rel=1e-7
    )


def test_kaplan_meier_group_column_keeps_the_data_values():
    """C2. ``table[table.group == 0]`` selected no rows: the labels were
    the strings '0.0' and '1.0'."""
    d = pd.DataFrame(
        {"t": [1.0, 2, 3, 4, 5, 6], "e": [1, 1, 0, 1, 1, 1], "g": [0.0, 0, 0, 1, 1, 1]}
    )
    km = sp.kaplan_meier(d, duration="t", event="e", group="g")
    table = km.survival_table
    assert table["group"].dtype == float
    # each group's table starts with its time-0 row
    assert len(table[table.group == 0]) == 3 and len(table[table.group == 1]) == 4
    assert km.median_survival[1] == km.median_survival["1.0"] == 5.0
    assert "Group: 0.0" in km.summary()


def test_bootstrap_resamples_are_one_specification_and_one_note():
    """C1. 500 replicates of one model printed 969 warnings."""
    rng = np.random.default_rng(0)
    n = 300
    d = pd.DataFrame({"x": rng.normal(size=n)})
    d["y_boot_note"] = d.x + rng.normal(size=n)
    d.loc[rng.choice(n, 30, replace=False), "y_boot_note"] = np.nan
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for b in range(30):
            r = sp.regress(
                "y_boot_note ~ x", data=d.sample(n, replace=True, random_state=b)
            )
    notes = [w for w in caught if "listwise" in str(w.message)]
    assert len(notes) == 1
    assert not [w for w in caught if "distinct specifications" in str(w.message)]
    assert r.model_info["multiplicity"]["specifications_tried"] == 1


# ------------------------------------------------------ Hansen, Econometrics
def test_design_check_interaction_search_matches_the_triple_loop():
    """B1 (also MHE B1). The Gram-matrix search finds the same explicit
    interactions (did = treat * post) as comparing every triple did."""
    from itertools import permutations

    from statspai.core._design_guardrails import _drop_interaction_factors

    def triple_loop(treatments, arrays):
        for c in list(treatments):
            for a, b in permutations([t for t in treatments if t != c], 2):
                if np.array_equal(arrays[c], arrays[a] * arrays[b]):
                    treatments = [t for t in treatments if t not in (a, b)]
                    break
        return treatments

    rng = np.random.default_rng(0)
    for _ in range(200):
        arrays = {f"v{i}": rng.integers(0, 2, 40).astype(float) for i in range(6)}
        names = list(arrays)
        for _ in range(int(rng.integers(0, 3))):
            a, b = rng.choice(names, 2, replace=False)
            arrays[f"p{len(arrays)}"] = arrays[a] * arrays[b]
        if rng.random() < 0.3:
            arrays["dup"] = arrays[names[0]].copy()
        keys = list(arrays)
        rng.shuffle(keys)
        assert _drop_interaction_factors(list(keys), arrays) == triple_loop(
            list(keys), arrays
        )


def test_panel_cluster_when_time_is_also_a_regressor():
    """B2. ``xtreg y x t, fe vce(robust)`` with t the xtset time variable
    raised "The column label 't' is not unique"."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {"id": np.repeat(np.arange(50), 4), "t": np.tile(np.arange(4), 50)}
    )
    df["x"] = rng.normal(size=200)
    df["y"] = df.x + 0.1 * df.t + rng.normal(size=200)
    df["t_copy"] = df.t.astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for method in ("fe", "re", "pooled"):
            a = sp.panel(
                df, "y ~ x + t", entity="id", time="t", method=method, cluster="id"
            )
            b = sp.panel(
                df, "y ~ x + t_copy", entity="id", time="t", method=method, cluster="id"
            )
            np.testing.assert_allclose(
                a.std_errors.to_numpy(), b.std_errors.to_numpy(), rtol=1e-12
            )


@pytest.fixture()
def unbalanced_panel():
    """The frame Stata 18 was run on for the xtreg / areg numbers below."""
    rng = np.random.default_rng(7)
    ids = np.repeat(np.arange(40), 5)
    df = pd.DataFrame(
        {
            "id": ids,
            "t": np.tile(np.arange(5), 40),
            "x1": rng.normal(size=200) + np.repeat(rng.normal(size=40), 5) + 3,
            "x2": rng.normal(size=200),
        }
    )
    df["y"] = (
        1.5
        + 0.8 * df.x1
        - 0.4 * df.x2
        + np.repeat(rng.normal(size=40), 5)
        + rng.normal(size=200)
    )
    return df.drop(index=[3, 17, 18, 90, 151]).reset_index(drop=True)


def test_panel_fe_reports_the_xtreg_constant(unbalanced_panel):
    """C3 (also Stock-Watson C2, C3). Stata 18: ``xtreg y x1 x2, fe`` gives
    _cons = 1.08261552799896 (SE 0.22342798422341; with vce(cluster id)
    0.21680485938082); ``areg y x1 x2, absorb(id)``: e(r2_a) =
    0.73344476150469."""
    kw = dict(entity="id", time="t", method="fe")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = sp.panel(unbalanced_panel, "y ~ x1 + x2", **kw)
        clustered = sp.panel(unbalanced_panel, "y ~ x1 + x2", cluster="id", **kw)
        no_time = sp.panel(unbalanced_panel, "y ~ x1 + x2", entity="id", method="fe")
    const = plain.model_info["constant"]
    assert const["estimate"] == pytest.approx(1.08261552799896, rel=1e-12)
    assert const["se"] == pytest.approx(0.22342798422341, rel=1e-11)
    assert clustered.model_info["constant"]["se"] == pytest.approx(
        0.21680485938082, rel=1e-11
    )
    assert plain.model_info["r2_adj_lsdv"] == pytest.approx(0.73344476150469, rel=1e-12)
    assert list(plain.params.index) == ["x1", "x2"]
    # Stata `xtset id`: no time variable needed for the within estimator
    np.testing.assert_allclose(
        no_time.params.to_numpy(), plain.params.to_numpy(), rtol=1e-12
    )


# ------------------------- Wooldridge, Cross Section and Panel Data (2002)
def test_panel_between_omits_what_the_unit_means_cannot_identify(unbalanced_panel):
    """B1. Period dummies are constant in the unit means of a balanced
    panel; ``xtreg, be`` omits them. Stata 18 on this frame without the
    dummies: x1 = 1.02558975242072 (SE 0.15225827813149)."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {"id": np.repeat(np.arange(50), 3), "t": np.tile(np.arange(3), 50)}
    )
    df["x"] = rng.normal(size=150) + np.repeat(rng.normal(size=50), 3)
    df["d1"] = (df.t == 1) * 1.0
    df["d2"] = (df.t == 2) * 1.0
    df["x_twice"] = 2 * df.x
    df["y"] = df.x + 0.3 * df.d1 + rng.normal(size=150)
    kw = dict(entity="id", time="t")
    with pytest.warns(UserWarning, match="omitted because of collinearity"):
        full = sp.panel(df, "y ~ x + d1 + d2", method="be", **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        short = sp.panel(df, "y ~ x", method="be", **kw)
        ref = sp.panel(unbalanced_panel, "y ~ x1 + x2", method="be", **kw)
        for method in ("re", "pooled"):
            a = sp.panel(df, "y ~ x + x_twice", method=method, **kw)
            b = sp.panel(df, "y ~ x", method=method, **kw)
            assert a.model_info["omitted"] == ["x_twice"]
            assert a.params["x"] == pytest.approx(b.params["x"], rel=1e-12)
    assert full.model_info["omitted"] == ["d1", "d2"]
    assert full.params["x"] == pytest.approx(short.params["x"], rel=1e-12)
    assert ref.params["x1"] == pytest.approx(1.02558975242072, rel=1e-11)
    assert ref.std_errors["x1"] == pytest.approx(0.15225827813149, rel=1e-10)


def test_sureg_cross_equation_restrictions_use_the_joint_covariance():
    """C3 (also MHE C2). Stata 18 after ``sureg (y1 x1 x2) (y2 x1 x3)``:
    ``nlcom [y1]x1/[y2]x1`` = 1.49570844457673 (SE 0.27837133368051)."""
    rng = np.random.default_rng(5)
    n = 200
    x1, x2, x3 = (rng.normal(size=n) for _ in range(3))
    e = rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], n)
    d = pd.DataFrame(
        dict(
            x1=x1,
            x2=x2,
            x3=x3,
            y1=1 + 0.5 * x1 + 0.3 * x2 + e[:, 0],
            y2=-1 + 0.4 * x1 + 0.7 * x3 + e[:, 1],
        )
    )
    r = sp.sureg({"y1": ("y1", ["x1", "x2"]), "y2": ("y2", ["x1", "x3"])}, d)
    ratio = sp.nlcom(r, "_b[y1:x1]/_b[y2:x1]")
    assert ratio["estimate"] == pytest.approx(1.49570844457673, rel=1e-10)
    assert ratio["se"] == pytest.approx(0.27837133368051, rel=1e-8)
    diff = sp.lincom(r, "y1:x1 - y2:x1")
    wald = sp.test(r, "y1:x1 = y2:x1")
    assert wald["statistic"] == pytest.approx(diff["z"] ** 2, rel=1e-10)
    np.testing.assert_allclose(
        np.sqrt(np.diag(r.vcov)), r.std_errors.to_numpy(), rtol=1e-12
    )


# --------------------------------------------- Stock and Watson; The Effect
def test_sumstats_takes_any_percentile():
    """Stock-Watson C1. 420 x 55% is the integer 231: Stata averages the
    231st and 232nd values; floating point makes numpy pick the 232nd."""
    d = pd.DataFrame({"x": np.arange(1, 421.0) ** 1.5})
    out = sp.sumstats(
        d,
        vars=["x"],
        stats=["p55", "p2.5"],
        percentile_method="stata",
        output="numeric",
    )
    x = np.sort(d.x.to_numpy())
    assert float(out.iloc[0, 0]) == pytest.approx((x[230] + x[231]) / 2, rel=1e-12)
    assert float(out.iloc[0, 1]) == pytest.approx(x[10], rel=1e-12)  # ceil(10.5) = 11th
    grid = sp.stata("_pctile x, p(5(5)95)", data=d)
    assert len(grid) == 19 and grid.loc[55.0] == pytest.approx(float(out.iloc[0, 0]))
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="unknown statistic"):
        sp.sumstats(d, vars=["x"], stats=["p100"])


def test_cem_weights_column_is_the_stata_weighting():
    """The Effect C2. cem_weights: treated 1, controls summing to the number
    of matched controls; a regression weighted by them gives the CEM ATT."""
    rng = np.random.default_rng(11)
    n = 600
    x1, x2 = rng.normal(size=n), rng.uniform(size=n)
    d = rng.binomial(1, 1 / (1 + np.exp(-0.8 * x1)))
    df = pd.DataFrame(dict(y=1 + d + x1 + rng.normal(size=n), d=d, x1=x1, x2=x2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.match(
            df, y="y", treat="d", covariates=["x1", "x2"], method="cem", n_bins=4
        )
        md = r.model_info["matched_data"]
        on = md[md.cem_weights > 0]
        wls = sp.regress("y ~ d", on, weights="cem_weights")
    controls = on[on._treated == 0]
    assert (on.loc[on._treated == 1, "cem_weights"] == 1).all()
    assert controls.cem_weights.sum() == pytest.approx(len(controls))
    assert wls.params["d"] == pytest.approx(r.estimate, rel=1e-10)
    assert r.weights.sum() == pytest.approx(md._weight.fillna(0).sum())


def test_survreg_proportional_hazards_metric_matches_streg_nohr():
    """Wooldridge CSP C2. Stata 18 ``streg x z, dist(weibull) nohr`` on this
    frame: x = -0.81899857278 (0.06330556833), z = 0.41123906820
    (0.10477408441), _cons = -1.53815749895 (0.09484897761), /ln_p =
    0.39488521455 (0.03948152370); ``dist(exponential)``: x =
    -0.594987884450 (0.055557600766)."""
    rng = np.random.default_rng(2)
    n = 500
    x = rng.normal(size=n)
    z = rng.binomial(1, 0.4, n)
    t = np.exp(1 + 0.5 * x - 0.3 * z) * rng.weibull(1.5, n)
    c = rng.exponential(8, n)
    d = pd.DataFrame(dict(t=np.minimum(t, c), e=(t <= c).astype(int), x=x, z=z))
    ph = sp.survreg(d, duration="t", event="e", x=["x", "z"], metric="ph")
    stata = {
        "x": (-0.81899857278, 0.06330556833),
        "z": (0.41123906820, 0.10477408441),
        "_cons": (-1.53815749895, 0.09484897761),
        "ln_p": (0.39488521455, 0.03948152370),
    }
    for name, (b, se) in stata.items():
        assert ph.params[name] == pytest.approx(b, rel=2e-9)
        assert ph.std_errors[name] == pytest.approx(se, rel=2e-9)
    ex = sp.survreg(
        d, duration="t", event="e", x=["x", "z"], dist="exponential", metric="ph"
    )
    assert ex.params["x"] == pytest.approx(-0.594987884450, rel=1e-9)
    assert ex.std_errors["x"] == pytest.approx(0.055557600766, rel=1e-9)
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="proportional"):
        sp.survreg(d, duration="t", event="e", x=["x"], dist="lognormal", metric="ph")
