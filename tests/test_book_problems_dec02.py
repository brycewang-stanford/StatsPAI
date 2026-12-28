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


# ---------------------------------------------------------------- batch 3
# Mastering 'Metrics and Mostly Harmless Econometrics reports.


def _grouped_frame():
    rng = np.random.default_rng(11)
    sizes = rng.integers(5, 25, 30)
    g = np.repeat(np.arange(30), sizes)
    n = len(g)
    x = (rng.normal(size=30)[g] + 0.5 * rng.normal(size=n)).round(4)
    w = rng.normal(size=n).round(4)
    y = (
        1 + 0.5 * x - 0.3 * w + 0.8 * rng.normal(size=30)[g] + rng.normal(size=n)
    ).round(4)
    pw = rng.uniform(0.5, 3, n).round(3)
    return pd.DataFrame(dict(y=y, x=x, w=w, g=g, pw=pw))


def test_moulton_anova_matches_the_factor_built_from_stata_loneway():
    """MHE C1. Stata 18 on this frame: ``reg y x w``; ``loneway`` of the
    residuals on g gives rho_e = 0.39045818891011; of x partialled out on w,
    0.70225684671985; of w partialled out on x, 0 (truncated). With
    ``1 + (V(n_g)/mean(n_g) + mean(n_g) - 1) * rho_e * rho_x`` the standard
    errors are x 0.16066569053954, w 0.06030775660510, _cons
    0.17243759659520."""
    d = _grouped_frame()
    fit = sp.regress("y ~ x + w", data=d)
    m = sp.moulton(fit, data=d, cluster="g", icc="anova")
    info = m.diagnostics["moulton"]
    assert info["rho_e"] == pytest.approx(0.39045818891011, rel=1e-12)
    assert info["rho_x"]["x"] == pytest.approx(0.70225684671985, rel=1e-12)
    assert info["rho_x"]["w"] == 0.0
    assert info["rho_x"]["Intercept"] == 1.0
    assert m.std_errors["x"] == pytest.approx(0.16066569053954, rel=1e-12)
    assert m.std_errors["w"] == pytest.approx(0.06030775660510, rel=1e-12)
    assert m.std_errors["Intercept"] == pytest.approx(0.17243759659520, rel=1e-12)
    # the coefficients are the fit's, and the covariance has the new diagonal
    assert (m.params == fit.params).all()
    assert np.sqrt(np.diag(m.data_info["var_cov"])) == pytest.approx(
        m.std_errors[m.data_info["var_names"]].to_numpy(), rel=1e-12
    )


def test_moulton_formula_is_the_within_group_cross_product_ratio():
    """MHE C1. Moulton's intraclass correlation computed independently:
    sum_g sum_{i != k} e_i e_k / (s^2 sum_g n_g (n_g - 1)), s^2 = e'e/(N-K)."""
    d = _grouped_frame()
    fit = sp.regress("y ~ x", data=d)
    m = sp.moulton(fit, data=d, cluster="g")
    e = pd.Series(np.asarray(fit.residuals(), dtype=float))
    by = e.groupby(d.g.to_numpy())
    cross = float((by.sum() ** 2).sum() - (e**2).sum())
    sizes = d.groupby("g").size()
    pairs = float((sizes * (sizes - 1)).sum())
    rho_e = cross / ((e @ e) / (len(d) - 2) * pairs)
    assert m.diagnostics["moulton"]["rho_e"] == pytest.approx(rho_e, rel=1e-12)
    factor = 1 + (sizes.var() / sizes.mean() + sizes.mean() - 1) * rho_e
    assert m.std_errors["Intercept"] == pytest.approx(
        fit.std_errors["Intercept"] * np.sqrt(factor), rel=1e-12
    )


def test_moulton_takes_2sls_and_refuses_what_it_cannot_correct():
    d = _grouped_frame()
    rng = np.random.default_rng(3)
    d["z"] = d.x + rng.normal(size=len(d))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        iv = sp.iv("y ~ (x ~ z) + w", data=d)
        m = sp.moulton(iv, data=d, cluster="g")
        clustered = sp.regress("y ~ x", data=d, cluster="g")
        weighted = sp.regress("y ~ x", data=d, weights="pw")
    assert (m.params == iv.params).all()
    assert m.std_errors["x"] > iv.std_errors["x"]
    assert set(m.diagnostics["moulton"]["factor"]) == set(iv.params.index)
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="clustered"):
        sp.moulton(clustered, data=d, cluster="g")
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="unweighted"):
        sp.moulton(weighted, data=d, cluster="g")
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="icc"):
        sp.moulton(sp.regress("y ~ x", data=d), data=d, cluster="g", icc="x")


def test_regress_reports_root_mse_as_stata():
    """MHE C3. Stata 18 on this frame: ``reg y x w`` e(rmse) =
    1.29618729314447; ``reg y x w [pw=pw]`` and ``[aw=pw]`` e(rmse) =
    1.28869869834636."""
    d = _grouped_frame()
    fit = sp.regress("y ~ x + w", data=d)
    assert fit.diagnostics["Root MSE"] == pytest.approx(1.29618729314447, rel=1e-13)
    assert fit.glance()["rmse"][0] == pytest.approx(1.29618729314447, rel=1e-13)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wfit = sp.regress("y ~ x + w", data=d, weights="pw")
    assert wfit.diagnostics["Root MSE"] == pytest.approx(1.28869869834636, rel=1e-13)


def test_sumstats_heads_ordinary_groups_by_value():
    """Mastering 'Metrics C1b: an insurance indicator is not a treatment."""
    d = pd.DataFrame(
        {"hi": [0, 0, 1, 1], "treated": [0, 1, 0, 1], "x": [1.0, 2.0, 3.0, 5.0]}
    )
    plain = sp.sumstats(d, vars=["x"], by="hi", stats=["mean"], output="numeric")
    # numeric output keys the groups by their values (1.48; was "0" / "1")
    assert [c[0] for c in plain.columns] == [0, 1]
    assert plain.iloc[0].tolist() == [1.5, 4.0]
    floats = sp.sumstats(
        d.assign(hi=d.hi.astype(float)), vars=["x"], by="hi", stats=["mean"],
        output="numeric",
    )  # fmt: skip
    assert [c[0] for c in floats.columns] == [0.0, 1.0]
    treat = sp.sumstats(d, vars=["x"], by="treated", stats=["mean"], output="numeric")
    assert [c[0] for c in treat.columns] == ["Control", "Treated"]
    named = sp.sumstats(
        d, vars=["x"], by="hi", stats=["mean"], output="numeric",
        by_labels={0: "Uninsured", 1: "Insured"},
    )  # fmt: skip
    assert [c[0] for c in named.columns] == ["Uninsured", "Insured"]


def test_iv_names_weights_in_its_signature():
    """Mastering 'Metrics C2."""
    import inspect

    params = inspect.signature(sp.iv).parameters
    assert "weights" in params and "weights_as" in params
    rng = np.random.default_rng(0)
    n = 400
    d = pd.DataFrame({"z": rng.normal(size=n), "w": rng.uniform(1, 3, n)})
    d["x"] = d.z + rng.normal(size=n)
    d["y"] = d.x + rng.normal(size=n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        named = sp.iv("y ~ (x ~ z)", d, weights="w", weights_as="sampling")
        # 2SLS with one instrument is the ratio of weighted covariances
        zc = d.z - np.average(d.z, weights=d.w)
        wald = float((d.w * zc * d.y).sum() / (d.w * zc * d.x).sum())
    assert named.params["x"] == pytest.approx(wald, rel=1e-10)


def test_collinear_scan_on_a_tall_design_names_the_same_columns():
    """Mastering 'Metrics B1: the scan runs on the R factor of the design;
    the columns it omits and the reasons are those of the design itself."""
    from statspai.core._collinear import independent_columns

    rng = np.random.default_rng(0)
    n, k = 5000, 12
    X = rng.normal(size=(n, k))
    X[:, 0] = 1.0
    X[:, 5] = 2 * X[:, 3]
    X[:, 8] = X[:, 1] + X[:, 2] - X[:, 4]
    X[:, 10] = 0.0
    X[:, 11] = 1e6
    names = ["Intercept"] + [f"x{j}" for j in range(1, k)]
    keep, omitted = independent_columns(X, names)
    assert keep == [0, 1, 2, 3, 4, 6, 7, 9]
    assert {o["variable"]: o["reason"] for o in omitted} == {
        "x5": "collinear with 'x3'",
        "x8": "linear combination of 'x1', 'x2', 'x4'",
        "x10": "zero column",
        "x11": "collinear with 'Intercept'",
    }
    # scanned backwards, the earlier member of each pair goes instead
    _, back = independent_columns(X, names, order=list(range(k))[::-1])
    assert {o["variable"] for o in back} == {"x11", "x10", "x3", "x1"}


def test_certified_residuals_equal_least_squares_residuals():
    """Mastering 'Metrics B1: the normal-equations route is taken only with
    its certificate, and then agrees with the orthogonal one."""
    from statspai.core._projection import gram_residualize, residualize

    rng = np.random.default_rng(1)
    n = 4000
    W = np.column_stack([np.ones(n), rng.normal(size=(n, 6))])
    W[:, 3] = 1900 + 50 * rng.uniform(size=n)  # far from centred
    M = rng.normal(size=(n, 2)) + W[:, [3]] * 0.01
    exact = M - W @ np.linalg.lstsq(W, M, rcond=None)[0]
    fast = gram_residualize(M, W)
    assert fast is not None
    assert np.max(np.abs(fast - exact)) < 1e-10
    assert np.max(np.abs(W.T @ fast)) < 1e-7 * n
    # nearly dependent columns fail the certificate and take the SVD
    near = W[:, 1] + 1e-7 * rng.normal(size=n)
    W_bad = np.column_stack([W, near])
    assert gram_residualize(M, W_bad) is None
    slow = residualize(M, W_bad)
    # the same space from well-conditioned columns: the small difference on
    # its own scale and the third column centred. The SVD
    # of the columns as they stand misses it by 3e-7.
    basis = np.column_stack([W, (near - W[:, 1]) * 1e7])
    basis[:, 3] -= 1925
    q = np.linalg.qr(basis)[0]
    want = M - q @ (q.T @ M)
    np.testing.assert_allclose(slow, want - q @ (q.T @ want), rtol=0, atol=1e-8)
    # a short design is left to the SVD as well
    assert gram_residualize(M[:20], W[:20]) is None


def test_qreg_says_when_the_solution_is_not_unique():
    """MHE C5. With one dummy regressor the fit is two group quantiles; when
    tau * n_group is an integer any value between two order statistics is
    optimal (Stata: "alternate solutions exist")."""
    rng = np.random.default_rng(1)
    d = pd.DataFrame({"t": np.repeat([0, 1], [40, 60])})
    d["y"] = rng.normal(size=100).round(3) + d.t
    with pytest.warns(UserWarning, match="alternate solutions exist"):
        flat = sp.qreg("y ~ t", data=d, quantile=0.5)
    assert flat.model_info["unique_solution"] is False

    # the reported vertex is a minimiser: so is the midpoint rule's answer
    def loss(b0, b1):
        u = d.y - b0 - b1 * d.t
        return float(np.sum(u * (0.5 - (u < 0))))

    m0, m1 = d.y[d.t == 0].median(), d.y[d.t == 1].median()
    assert loss(flat.params["Intercept"], flat.params["t"]) == pytest.approx(
        loss(m0, m1 - m0), rel=1e-12
    )
    odd = d.iloc[1:-1]  # 39 and 59 observations: unique medians
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        unique = sp.qreg("y ~ t", data=odd, quantile=0.5)
    assert unique.model_info["unique_solution"] is True
    assert unique.params["Intercept"] == pytest.approx(odd.y[odd.t == 0].median())


def test_qreg_without_regressors_is_the_sample_quantile():
    """MUS A6: ``y ~ 1`` raised IndexError."""
    rng = np.random.default_rng(2)
    d = pd.DataFrame({"y": rng.normal(size=201).round(3)})
    fit = sp.qreg("y ~ 1", data=d, quantile=0.5)
    assert list(fit.params.index) == ["Intercept"]
    assert fit.params["Intercept"] == pytest.approx(d.y.median(), abs=1e-9)
    assert fit.estimate == pytest.approx(d.y.median(), abs=1e-9)


def test_small_interface_fixes_of_the_mhe_report():
    """MHE C6 and C2."""
    import inspect

    d = _grouped_frame()
    lw = sp.loneway(d, "y", "g")
    assert lw.icc == lw.to_dict()["estimates"]["icc"] == lw.rho
    with pytest.raises(AttributeError, match="no attribute 'nope'"):
        lw.nope
    tt = sp.ttest(d.assign(h=(d.g > 14) + 1), "y", by="h")
    assert tt.group(1)["n"] == (d.g <= 14).sum()
    assert tt.group(2.0)["mean"] == pytest.approx(d.y[d.g > 14].mean())
    with pytest.raises(KeyError, match="not a group"):
        tt.group(3)
    logit = sp.logit("b ~ x", data=d.assign(b=(d.y > 1).astype(int)))
    shown = inspect.signature(logit.predict).parameters
    assert not [name for name in shown if name.startswith("_")]
    assert list(shown)[:3] == ["X_new", "pred_type", "cutoff"]
    sur = sp.sureg({"a": ("y", ["x"]), "b": ("w", ["x"])}, d)
    tidy = sur.tidy()
    z = 1.959963984540054
    assert tidy["conf_low"].to_numpy() == pytest.approx(
        (sur.params - z * sur.std_errors).to_numpy()
    )
    assert tidy["conf_high"].notna().all()


def _dk_panel():
    rng = np.random.default_rng(5)
    n_unit, n_t = 12, 15
    i = np.repeat(np.arange(n_unit), n_t)
    t = np.tile(np.arange(n_t), n_unit)
    f = rng.normal(size=n_t).cumsum() * 0.3
    x = (rng.normal(size=n_unit * n_t) + 0.5 * f[t]).round(4)
    z = rng.normal(size=n_unit * n_t).round(4)
    y = (
        1
        + 0.5 * x
        - 0.2 * z
        + rng.normal(size=n_unit)[i]
        + f[t]
        + rng.normal(size=n_unit * n_t)
    ).round(4)
    return pd.DataFrame(dict(id=i, t=t, y=y, x=x, z=z))


#: Stata 18, xtscc (SSC): ``xtscc y x z, lag(L)`` and ``xtscc y x z, fe
#: lag(L)`` after ``xtset id t``; standard errors of x, z (and _cons).
_XTSCC = {
    ("pooled", 0): (0.11732893091839, 0.11606697225580, 0.08478448594130),
    ("fe", 0): (0.10214556711063, 0.08117770373646),
    ("pooled", 2): (0.12134610913217, 0.12037424530904, 0.08084558793905),
    ("fe", 2): (0.08459397478033, 0.06972656461071),
    ("pooled", 4): (0.11824959073881, 0.11524380097253, 0.08019540225028),
    ("fe", 4): (0.07165126737060, 0.05977240268511),
}


@pytest.mark.parametrize("method,lag", sorted(_XTSCC))
def test_driscoll_kraay_lags_and_xtscc_scaling(method, lag):
    """MUS B4: no lag option, and a scaling that is not xtscc's."""
    d = _dk_panel()
    kw = dict(entity="id", time="t", method=method, robust="driscoll-kraay")
    fit = sp.panel(d, "y ~ x + z", dk_lags=lag, ssc="stata", **kw)
    names = ["x", "z"] + (["Intercept"] if method == "pooled" else [])
    assert fit.std_errors[names].to_numpy() == pytest.approx(
        _XTSCC[(method, lag)], rel=1e-11
    )
    assert fit.data_info["df_inference"] == 14  # xtscc: t(T - 1)
    # without ssc= the same kernel sum carries linearmodels' factor
    n, t_n, k_xtscc = len(d), 15, 3
    k_lm = 3 if method == "pooled" else 2 + 12
    ratio = (n / (n - k_lm)) / ((t_n / (t_n - 1)) * ((n - 1) / (n - k_xtscc)))
    lm = sp.panel(d, "y ~ x + z", dk_lags=lag, **kw)
    assert lm.std_errors["x"] ** 2 == pytest.approx(
        fit.std_errors["x"] ** 2 * ratio, rel=1e-10
    )


def test_driscoll_kraay_default_lag_and_unbalanced_panel_match_xtscc():
    """MUS B4. ``xtscc y x z, fe`` picks lag 2 here (floor(4 (15/100)^(2/9)));
    on the panel with rows 3, 40, 41, 100 dropped ``xtscc y x z, lag(2)``
    gives x 0.12301490567450, _cons 0.07926754448672 and ``, fe lag(2)``
    x 0.08874363757478, z 0.07035432915506."""
    d = _dk_panel()
    kw = dict(entity="id", time="t", robust="driscoll-kraay", ssc="stata")
    fe = sp.panel(d, "y ~ x + z", method="fe", **kw)
    assert fe.std_errors["x"] == pytest.approx(_XTSCC[("fe", 2)][0], rel=1e-11)
    u = d.drop(index=[3, 40, 41, 100]).reset_index(drop=True)
    pooled = sp.panel(u, "y ~ x + z", method="pooled", dk_lags=2, **kw)
    assert pooled.std_errors["x"] == pytest.approx(0.12301490567450, rel=1e-11)
    assert pooled.std_errors["Intercept"] == pytest.approx(0.07926754448672, rel=1e-11)
    fe_u = sp.panel(u, "y ~ x + z", method="fe", dk_lags=2, **kw)
    assert fe_u.std_errors["x"] == pytest.approx(0.08874363757478, rel=1e-11)
    assert fe_u.std_errors["z"] == pytest.approx(0.07035432915506, rel=1e-11)


def test_dk_lags_is_refused_where_it_would_be_ignored():
    d = _dk_panel()
    kw = dict(entity="id", time="t")
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="dk_lags"):
        sp.panel(d, "y ~ x + z", method="fe", robust="robust", dk_lags=2, **kw)
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="periods"):
        sp.panel(d, "y ~ x", method="fe", robust="driscoll-kraay", dk_lags=40, **kw)
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="xtscc"):
        sp.panel(d, "y ~ x", method="re", robust="driscoll-kraay", ssc="stata", **kw)


def test_fe_reports_the_variance_components_of_xtreg_fe(unbalanced_panel):
    """POE C6. Stata 18 ``xtreg y x1 x2, fe`` on this unbalanced panel:
    e(sigma_u) = 0.95243226518059, e(sigma_e) = 0.91376175053623, e(rho) =
    0.52071270024852; ``xttest0`` after ``xtreg, re``: chibar2(01) =
    77.14068586548007, the p-value half the chi2(1) one."""
    d = unbalanced_panel
    fe = sp.panel(d, "y ~ x1 + x2", entity="id", time="t", method="fe")
    assert fe.model_info["sigma_u"] == pytest.approx(0.95243226518059, rel=1e-12)
    assert fe.model_info["sigma_e"] == pytest.approx(0.91376175053623, rel=1e-12)
    assert fe.model_info["rho"] == pytest.approx(0.52071270024852, rel=1e-12)
    lm = sp.panel(d, "y ~ x1 + x2", entity="id", time="t", method="re").bp_lm_test()
    assert lm["statistic"] == pytest.approx(77.14068586548007, rel=1e-12)
    assert lm["pvalue_one_sided"] == pytest.approx(lm["pvalue"] / 2, rel=1e-12)


def test_nlcom_reads_statas_equation_spelling():
    """MHE C2: ``nlcom [lwklywge]_b[z] / [educ]_b[z]`` after ``sureg``."""
    rng = np.random.default_rng(0)
    n = 300
    d = pd.DataFrame({"z": rng.normal(size=n)})
    d["educ"] = d.z + rng.normal(size=n)
    d["lw"] = 0.1 * d.educ + rng.normal(size=n)
    sur = sp.sureg({"educ": ("educ", ["z"]), "lw": ("lw", ["z"])}, d)
    ours = sp.nlcom(sur, "_b[lw:z] / _b[educ:z]")
    for spelling in ("[lw]_b[z] / [educ]_b[z]", "[lw]z / [educ]z"):
        stata = sp.nlcom(sur, spelling)
        assert stata["estimate"] == ours["estimate"]
        assert stata["se"] == ours["se"]
    assert ours["estimate"] == pytest.approx(
        sur.params["lw:z"] / sur.params["educ:z"], rel=1e-14
    )


def _iv_frame(n=300):
    rng = np.random.default_rng(0)
    d = pd.DataFrame(
        {
            "z": rng.normal(size=n),
            "w": rng.normal(size=n),
            "g": rng.integers(0, 20, n),
        }
    )
    d["x"] = d.z + rng.normal(size=n)
    d["y"] = d.x + d.w + rng.normal(size=n)
    return d


def test_residuals_refuses_a_type_it_does_not_have():
    """MUS C1: ``residuals("pearson")`` returned response residuals, the
    string read as a true ``as_series``."""
    d = _iv_frame()
    fit = sp.regress("y ~ x", data=d)
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="as_series"):
        fit.residuals("pearson")
    assert len(fit.residuals()) == len(d)
    assert fit.residuals(as_series=True).index.equals(d.index)


def test_regress_clusters_with_repeated_row_labels():
    """MUS C2: rows replicated with ``.loc`` keep their labels."""
    d = _iv_frame()
    twice = pd.concat([d, d.iloc[:20]])
    a = sp.regress("y ~ x", data=twice, cluster="g")
    b = sp.regress("y ~ x", data=twice.reset_index(drop=True), cluster="g")
    assert a.std_errors["x"] == b.std_errors["x"]
    holed = twice.copy()
    holed.iloc[5, 0] = np.nan
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="reset_index"):
        sp.regress("y ~ x + z", data=holed, cluster="g")


def test_weakrobust_uses_one_sample_for_every_part():
    """MUS C4: with a missing control the CLR test and the confidence sets
    failed silently while the AR test used the complete rows."""
    d = _iv_frame()
    holed = d.copy()
    holed.loc[:19, "w"] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = sp.weakrobust(holed, y="y", endog="x", instruments=["z"], exog=["w"])
        ref = sp.weakrobust(
            holed.dropna(), y="y", endog="x", instruments=["z"], exog=["w"]
        )
    assert got.n == 280 and got["n_dropped"] == 20
    assert got.get("clr_error") is None
    assert got.get("weak_iv_ci_error") is None
    for key in ("ar_stat", "clr_stat", "first_stage_F"):
        assert got[key] == pytest.approx(ref[key], rel=1e-12)
