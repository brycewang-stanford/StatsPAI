"""Known truths of the choice models: constrained ``mlogit``, ``mlogtest``,
``rologit``, ``hevlogit``, ``score_test`` and the options of ``mixlogit`` and
``mprobit``.

Every check is an identity (one model nested in, or rewritten as, another) or
a brute-force computation. Comparisons with Stata and R are in
``tests/reference_parity/test_{discrete_choice,choice_models,probit_systems}
_parity.py``.
"""

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import (
    ColumnNotFound,
    ConvergenceWarning,
    DataInsufficient,
    MethodIncompatibility,
)

TIGHT = 1e-7  # two Newton optimisations of the same likelihood


# --- data --------------------------------------------------------------------


@pytest.fixture(scope="module")
def wide():
    """An outcome with four categories, 500 rows, a non-default index."""
    rng = np.random.default_rng(11)
    n = 500
    d = pd.DataFrame({"x": rng.normal(size=n), "b": rng.integers(0, 2, n)})
    u = np.column_stack(
        [np.zeros(n), 0.3 + 0.8 * d.x, -0.2 + 0.4 * d.b, 0.5 * d.x - 0.3 * d.b]
    ) + rng.gumbel(size=(n, 4))
    d["y"] = u.argmax(axis=1) + 1
    d.index = np.arange(n) * 3 + 7
    return d


@pytest.fixture(scope="module")
def panel():
    """Choice among three alternatives, 80 people with 4 choices each."""
    rng = np.random.default_rng(5)
    n = 320
    d = pd.DataFrame(
        {
            "case": np.repeat(np.arange(n), 3),
            "alt": np.tile(["a", "b", "c"], n),
            "pid": np.repeat(np.arange(80), 12),
            "p": rng.normal(size=3 * n),
            "q": rng.normal(size=3 * n),
            "z": np.repeat(rng.normal(size=n), 3),
        }
    )
    taste = np.repeat(1.0 + 0.8 * rng.normal(size=80), 12)
    u = (taste * d.p - 0.5 * d.q + rng.gumbel(size=3 * n)).to_numpy().reshape(n, 3)
    d["c"] = (np.arange(3) == u.argmax(axis=1)[:, None]).astype(int).ravel()
    return d


@pytest.fixture(scope="module")
def scaled():
    """Gumbel errors whose scale is 1, 1.6 and 0.7."""
    rng = np.random.default_rng(21)
    n = 500
    d = pd.DataFrame(
        {
            "case": np.repeat(np.arange(n), 3),
            "alt": np.tile(["a", "b", "c"], n),
            "p": rng.normal(size=3 * n),
            "q": rng.normal(size=3 * n),
        }
    )
    e = rng.gumbel(size=(n, 3)) * [1.0, 1.6, 0.7]
    u = (1.2 * d.p - 0.8 * d.q).to_numpy().reshape(n, 3) + e
    d["c"] = (np.arange(3) == u.argmax(axis=1)[:, None]).astype(int).ravel()
    return d


# --- mlogit(constraints=) ----------------------------------------------------


def test_a_constraint_of_zero_is_the_model_without_the_variable(wide):
    full = [f"[{j}]b = 0" for j in (2, 3, 4)]
    fit = sp.mlogit("y ~ x + b", wide, constraints=full)
    small = sp.mlogit("y ~ x", wide)
    assert fit.model_info["ll"] == pytest.approx(small.model_info["ll"], rel=1e-10)
    for j in (2, 3, 4):
        assert fit.params[f"[{j}]b"] == 0.0 and fit.std_errors[f"[{j}]b"] == 0.0
        assert fit.params[f"[{j}]x"] == pytest.approx(
            small.params[f"[{j}]x"], abs=TIGHT
        )
        assert fit.std_errors[f"[{j}]x"] == pytest.approx(
            small.std_errors[f"[{j}]x"], rel=1e-6
        )


def test_constraints_across_equations_hold_and_cost_likelihood(wide):
    free = sp.mlogit("y ~ x + b", wide)
    fit = sp.mlogit("y ~ x + b", wide, constraints="[2]x = [4]x")
    assert fit.params["[2]x"] == pytest.approx(fit.params["[4]x"], abs=1e-12)
    assert fit.model_info["ll"] < free.model_info["ll"]
    pair = np.zeros((1, 9))
    names = list(free.params.index)
    pair[0, names.index("[2]x")], pair[0, names.index("[4]x")] = 1.0, -1.0
    same = sp.mlogit("y ~ x + b", wide, constraints=(pair, [0.0]))
    np.testing.assert_allclose(same.params, fit.params, atol=TIGHT)


def test_mlogit_constraints_that_name_no_coefficient_are_refused(wide):
    with pytest.raises(MethodIncompatibility):
        sp.mlogit("y ~ x", wide, constraints="[2]nope = 0")


# --- mlogtest ------------------------------------------------------------------


def test_likelihood_ratio_tests_equal_refitted_models(wide):
    fit = sp.mlogit("y ~ x + b", wide)
    out = sp.mlogtest(fit, ["lr", "lrcombine"]).tidy().set_index(["test", "term"])
    without = sp.mlogit("y ~ b", wide)
    lr = 2 * (fit.model_info["ll"] - without.model_info["ll"])
    assert out.loc[("lr", "x"), "chi2"] == pytest.approx(lr, rel=1e-8)
    assert out.loc[("lr", "x"), "df"] == 3
    merged = sp.mlogit("y ~ x + b", wide, constraints=["[2]x = [3]x", "[2]b = [3]b"])
    lr = 2 * (fit.model_info["ll"] - merged.model_info["ll"])
    assert out.loc[("lrcombine", "2 & 3"), "chi2"] == pytest.approx(lr, rel=1e-6)


def test_wald_test_is_the_quadratic_form(wide):
    fit = sp.mlogit("y ~ x + b", wide)
    out = sp.mlogtest(fit, "wald", variables="x").tidy()
    names = ["[2]x", "[3]x", "[4]x"]
    b, V = fit.params[names].to_numpy(), fit.vcov().loc[names, names].to_numpy()
    assert out["chi2"].tolist() == pytest.approx([b @ np.linalg.solve(V, b)], rel=1e-9)


def test_small_hsiao_depends_on_the_split_only(wide):
    fit = sp.mlogit("y ~ x", wide)
    half = pd.Series(np.arange(len(wide)) % 2, index=wide.index)
    shuffled = half.sample(frac=1.0, random_state=0)
    a = sp.mlogtest(fit, "smhsiao", split=half).tidy()
    b = sp.mlogtest(fit, "smhsiao", split=shuffled, seed=99).tidy()
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 4  # the base outcome is left out in turn as well


def test_mlogtest_refuses_other_models_and_tests(wide):
    with pytest.raises(MethodIncompatibility):
        sp.mlogtest(sp.regress("x ~ b", wide))
    with pytest.raises(MethodIncompatibility):
        sp.mlogtest(sp.mlogit("y ~ x", wide), "brant")


# --- rologit -------------------------------------------------------------------


@pytest.fixture(scope="module")
def ranking():
    rng = np.random.default_rng(3)
    n, J = 120, 4
    d = pd.DataFrame(
        {
            "id": np.repeat(np.arange(n), J),
            "v": rng.normal(size=n * J),
            "w": rng.normal(size=n * J),
        }
    )
    u = (0.8 * d.v - 0.4 * d.w + rng.gumbel(size=n * J)).to_numpy().reshape(n, J)
    d["rank"] = (stats.rankdata(u, axis=1)).astype(int).ravel()
    return d


def test_rologit_is_clogit_on_the_exploded_data(ranking):
    rows = []
    for case, block in ranking.groupby("id"):
        block = block.sort_values("rank", ascending=False)
        for stage in range(3):
            part = block.iloc[stage:].copy()
            part["case"] = 10 * case + stage
            part["c"] = [1] + [0] * (len(part) - 1)
            rows.append(part)
    exploded = sp.clogit("c ~ v + w", pd.concat(rows), group="case")
    fit = sp.rologit("rank ~ v + w", ranking, group="id")
    np.testing.assert_allclose(fit.params, exploded.params[["v", "w"]], atol=TIGHT)
    np.testing.assert_allclose(
        fit.std_errors, exploded.std_errors[["v", "w"]], rtol=1e-6
    )
    assert fit.model_info["ll"] == pytest.approx(exploded.model_info["ll"], rel=1e-10)


def test_rologit_reverse_and_first_choice_only(ranking):
    fit = sp.rologit("rank ~ v + w", ranking, group="id")
    d = ranking.assign(best_is_1=5 - ranking["rank"], top=(ranking["rank"] == 4) * 1)
    other = sp.rologit(
        "best_is_1 ~ v + w", d, group="id", reverse=True, incomplete=None
    )
    np.testing.assert_allclose(other.params, fit.params, atol=1e-9)
    first = sp.rologit("top ~ v + w", d, group="id")
    choice = sp.clogit("top ~ v + w", d, group="id")
    np.testing.assert_allclose(first.params, choice.params, atol=TIGHT)


def test_exact_ties_sum_over_the_orders_of_the_tie(ranking):
    d = ranking.assign(tied=ranking["rank"].replace({4: 3}))  # first two tied
    fit = sp.rologit("tied ~ v + w", d, group="id")
    b = fit.params.to_numpy()
    total = 0.0
    for _, block in d.groupby("id"):
        block = block.sort_values("tied", ascending=False)
        eta = block[["v", "w"]].to_numpy() @ b
        prob = 0.0
        for order in itertools.permutations(range(2)):
            seq = [*order, 2, 3]
            prob += np.prod(
                [np.exp(eta[s]) / np.exp(eta[seq[i:]]).sum() for i, s in enumerate(seq)]
            )
        total += np.log(prob)
    assert fit.model_info["ll"] == pytest.approx(total, rel=1e-10)


def test_rologit_bad_input(ranking):
    tied = ranking.assign(tied=ranking["rank"].replace({4: 3}))
    with pytest.raises(MethodIncompatibility):
        sp.rologit("tied ~ v", tied, group="id", ties="none")
    with pytest.raises(MethodIncompatibility):
        sp.rologit("rank ~ v", ranking, group="id", ties="cox")


# --- hevlogit and score_test -----------------------------------------------------


def test_hevlogit_probabilities_and_nesting(scaled):
    hev = sp.hevlogit("c ~ p + q", scaled, group="case", alt="alt")
    homo = sp.clogit("c ~ p + q", scaled, group="case", alt="alt")
    info = hev.model_info
    assert info["ll_homoskedastic"] == pytest.approx(homo.model_info["ll"], rel=1e-9)
    assert info["ll"] >= info["ll_homoskedastic"]
    share = hev.predict().groupby(scaled["case"]).sum()
    np.testing.assert_allclose(share, 1.0, atol=1e-10)
    truth = {"p": 1.2, "q": -0.8, "scale:b": 1.6, "scale:c": 0.7}
    for name, value in truth.items():
        assert abs(hev.params[name] - value) < 3.5 * hev.std_errors[name]


def test_hevlogit_accurate_rule_against_direct_integration(scaled):
    """One probability of the fitted model by brute-force trapezoid."""
    hev = sp.hevlogit("c ~ p", scaled, group="case", alt="alt")
    b = hev.params
    v = b["p"] * scaled["p"].to_numpy()[:3] + [0, b["b:Intercept"], b["c:Intercept"]]
    s = np.array([1.0, b["scale:b"], b["scale:c"]])
    e = np.linspace(-15, 60, 400_001)  # standard Gumbel error of alternative b
    others = np.exp(-sum(np.exp(-(v[1] - v[j] + s[1] * e) / s[j]) for j in (0, 2)))
    f = np.exp(-e - np.exp(-e)) * others
    assert hev.predict().iloc[1] == pytest.approx(np.trapezoid(f, e), abs=1e-9)


def test_hevlogit_ignores_row_order_and_refuses_bad_input(scaled):
    fit = sp.hevlogit("c ~ p", scaled, group="case", alt="alt")
    mixed_up = sp.hevlogit(
        "c ~ p", scaled.sample(frac=1.0, random_state=2), group="case", alt="alt"
    )
    np.testing.assert_allclose(mixed_up.params, fit.params, atol=1e-7)
    two = scaled.query("alt != 'c'")
    with pytest.raises(DataInsufficient):  # one scale is not identified
        sp.hevlogit("c ~ p", two, group="case", alt="alt")
    with pytest.raises(ColumnNotFound):
        sp.hevlogit("c ~ nope", scaled, group="case", alt="alt")


def test_hevlogit_at_the_boundary_warns_and_reports_no_standard_errors(panel):
    """Random tastes, not scales: one scale runs to zero in this sample."""
    with pytest.warns(ConvergenceWarning, match="error scale of 'b' goes to zero"):
        fit = sp.hevlogit("c ~ p + q", panel, group="case", alt="alt")
    assert not fit.model_info["converged"] and fit.model_info["at_boundary"]
    assert fit.std_errors.isna().all()
    assert fit.model_info["ll"] >= fit.model_info["ll_homoskedastic"]


def test_score_test_of_a_regressor_is_the_textbook_quadratic_form(panel):
    fit = sp.clogit("c ~ p", panel, group="case")
    out = sp.score_test(fit, panel, add=["q"], information="hessian")
    X = panel[["p", "q"]].to_numpy().reshape(-1, 3, 2)
    P = np.exp(X[:, :, 0] * fit.params.iloc[0])
    P /= P.sum(axis=1, keepdims=True)
    mean = np.einsum("nj,njk->nk", P, X)
    chosen = panel["c"].to_numpy().reshape(-1, 3).argmax(axis=1)
    score = (X[np.arange(len(X)), chosen] - mean).sum(axis=0)
    info = np.einsum("nj,njk,njl->kl", P, X, X) - mean.T @ mean
    assert score[0] == pytest.approx(0.0, abs=1e-6)
    assert out["statistic"] == pytest.approx(
        score @ np.linalg.solve(info, score), rel=1e-7
    )
    assert out["df"] == 1


def test_score_test_of_random_coefficients_sees_the_panel(panel):
    """The tastes vary over people: the panel form has the power."""
    fit = sp.clogit("c ~ p + q", panel, group="case")
    p = sp.score_test(fit, panel, random=["p"], id="pid")
    q = sp.score_test(fit, panel, random=["q"], id="pid")
    assert p["pvalue"] < 0.01  # sd 0.8
    assert q["pvalue"] > 0.05  # sd 0
    assert p["df"] == q["df"] == 1


def test_score_test_needs_exactly_one_alternative_model(panel):
    fit = sp.clogit("c ~ p", panel, group="case")
    with pytest.raises(MethodIncompatibility):
        sp.score_test(fit, panel)
    with pytest.raises(MethodIncompatibility):
        sp.score_test(sp.regress("p ~ q", panel), panel, add=["z"])


# --- mixlogit --------------------------------------------------------------------


def test_zero_mean_normal_has_no_mean_parameter(panel):
    c = (panel["alt"] == "c") * 1.0
    fit = sp.mixlogit(
        panel.assign(is_c=c, err_c=c),
        y="c",
        chid="case",
        x_fixed=["p", "q", "is_c"],
        x_random=["err_c"],
        random_dist={"err_c": "zero_mean_normal"},
        panel_id="pid",
        n_draws=50,
    )
    assert "mean_err_c" not in fit.params.index
    assert "sd_err_c" in fit.params.index


@pytest.mark.filterwarnings("ignore:mixlogit")
@pytest.mark.parametrize(
    "dist", ["censored_normal", "truncated_normal", "johnson_sb", "lognormal"]
)
def test_coefficients_stay_in_the_support_of_the_distribution(panel, dist):
    from statspai.regression._mixed_distributions import draw_coefficient

    z = np.linspace(-6, 6, 1001)
    beta = np.asarray(draw_coefficient(dist, 0.4, 1.3, z)[0])
    assert beta.min() >= 0.0
    if dist == "censored_normal":
        assert np.mean(beta == 0.0) == pytest.approx(
            np.mean(0.4 + 1.3 * z <= 0), abs=1e-12
        )
    if dist == "johnson_sb":
        assert beta.max() <= 1.0


def test_correlated_list_frees_only_the_named_covariance(panel):
    d = panel.assign(z3=panel["z"] * (panel["alt"] == "b"))
    fit = sp.mixlogit(
        d,
        y="c",
        chid="case",
        x_random=["p", "q", "z3"],
        panel_id="pid",
        correlated=["p", "q"],
        n_draws=30,
    )
    names = list(fit.params.index)
    assert sum(n.startswith("L[") for n in names) == 3
    assert "sd_z3" in names
    assert fit.model_info["cholesky_names"] == ["p", "q"]


def test_mixlogit_refuses_unknown_or_impossible_requests(panel):
    common = {"y": "c", "chid": "case", "x_random": ["p", "q"], "n_draws": 10}
    with pytest.raises(MethodIncompatibility):
        sp.mixlogit(panel, random_dist={"p": "beta"}, **common)
    with pytest.raises(MethodIncompatibility):
        sp.mixlogit(panel, random_dist={"p": "uniform"}, correlated=True, **common)
    with pytest.raises(MethodIncompatibility):
        sp.mixlogit(panel, correlated=["p", "nope"], **common)


# --- mprobit -----------------------------------------------------------------------


@pytest.fixture(scope="module")
def two_way():
    """Two alternatives: the multinomial probit is a probit."""
    rng = np.random.default_rng(8)
    n = 300
    x = rng.normal(size=n)
    y = (0.2 + 0.7 * x + rng.normal(size=n) > 0).astype(int)
    wide = pd.DataFrame({"id": np.arange(n), "x": x, "y": y, "g": np.arange(n) % 25})
    long = wide.loc[wide.index.repeat(2)].reset_index(drop=True)
    long["alt"] = np.tile([0, 1], n)
    long["c"] = (long["alt"] == long["y"]).astype(int)
    return wide, long


@pytest.mark.parametrize(
    "ours, theirs",
    [
        ({}, {}),
        ({"vce": "robust"}, {"robust": "hc1"}),
        ({"cluster": "g"}, {"cluster": "g"}),
    ],
)
def test_mprobit_with_two_alternatives_is_a_probit(two_way, ours, theirs):
    wide, long = two_way
    fit = sp.mprobit(
        long,
        "c",
        case_vars=["x"],
        chid="id",
        alt="alt",
        correlation="independent",
        stddev="homoskedastic",
        **ours,
    )
    ref = sp.probit("y ~ x", wide, **theirs)
    assert fit.model_info["ll"] == pytest.approx(ref.model_info["ll"], rel=1e-10)
    # the same model up to the scale of the latent errors
    z = (fit.params / fit.std_errors).loc[["1:x", "1:_cons"]].to_numpy()
    z_ref = (ref.params / ref.std_errors).loc[["x", "Intercept"]].to_numpy()
    if "vce" in ours:  # N/(N-1) here (Stata), N/(N-k) for hc1 of sp.probit
        z_ref = z_ref * np.sqrt((300 / 298) / (300 / 299))
    np.testing.assert_allclose(z, z_ref, rtol=2e-5)


def test_mprobit_start_and_maxiter_zero(two_way):
    _, long = two_way
    options = {"case_vars": ["x"], "chid": "id", "alt": "alt"}
    options.update(correlation="independent", stddev="homoskedastic")
    fit = sp.mprobit(long, "c", **options)
    there = sp.mprobit(long, "c", start=fit.params, maxiter=0, **options)
    assert there.model_info["ll"] == pytest.approx(fit.model_info["ll"], rel=1e-13)
    assert there.model_info["evaluated_at_start"]
    np.testing.assert_allclose(there.std_errors, fit.std_errors, rtol=1e-8)
    with pytest.raises(MethodIncompatibility):
        sp.mprobit(long, "c", start=[0.0], **options)
