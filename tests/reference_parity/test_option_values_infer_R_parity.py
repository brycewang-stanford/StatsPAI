"""Options of the inference, sensitivity and weak-instrument functions.

References: ``_fixtures/option_values_infer_R.json``, written by
``_generate_option_values_infer_R.R`` (estimatr 2.0.0, sandwich, DOS2, ipd,
base R), and ``_fixtures/option_values_infer_Stata.csv``, written by
``_generate_option_values_infer_Stata.do`` (``tebalance``, ``power``), both
from ``option_values_infer.csv``. The tests at the end are equality tests of options that only pass a value on.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "option_values_infer_R.json").read_text(encoding="utf-8"))
S = pd.read_csv(
    FX / "option_values_infer_Stata.csv", float_precision="round_trip", na_values="."
).set_index("key")
TIGHT = 1e-9


@pytest.fixture(scope="module")
def d():
    return pd.read_csv(FX / "option_values_infer.csv", float_precision="round_trip")


def _table(r):
    return [r.estimate, r.se, r.model_info["df"], r.pvalue, *r.ci]


# ------------------------------------------------------ blocked experiments
@pytest.mark.parametrize("key, last", [("dim_hybrid", 99), ("dim_small", 14)])
def test_difference_in_means_small_blocks(d, key, last):
    r = sp.difference_in_means(d[d["bl"] <= last], "y", treat="d", blocks="bl")
    assert r.model_info["design"] == R[key]["design"]
    np.testing.assert_allclose(_table(r), R[key]["row"], rtol=TIGHT)


def test_lm_lin_in_blocks(d):
    r = sp.lm_lin(d[d["big"] == 1], "y", "d", ["x1", "x2"], blocks="bl")
    np.testing.assert_allclose([r.estimate, r.se], R["lm_lin_blocks"], rtol=TIGHT)


def test_multiway_cluster_vcov_n_params(d):
    """The dummies swept out, their number passed as ``n_params``."""
    ref = R["multiway"]
    dm = d[["y", "d", "x1"]] - d.groupby("bl")[["y", "d", "x1"]].transform("mean")
    X = dm[["d", "x1"]].to_numpy()
    e = dm["y"].to_numpy() - X @ np.linalg.lstsq(X, dm["y"].to_numpy(), rcond=None)[0]
    V = sp.multiway_cluster_vcov(
        X, e, [d["g"].to_numpy(), d["h"].to_numpy()], n_params=ref["k"]
    )
    np.testing.assert_allclose(V, ref["V"], rtol=TIGHT)


@pytest.mark.parametrize("target", [None, "x2", 1])
def test_ppi_ols_without_a_constant(d, target):
    lab = d["id"] % 3 == 0
    r = sp.ppi_ols(
        X=d.loc[lab, ["x1", "x2"]],
        y=d.loc[lab, "y"],
        yhat=d.loc[lab, "f"],
        X_unlabeled=d.loc[~lab, ["x1", "x2"]],
        yhat_unlabeled=d.loc[~lab, "f"],
        tune=False,
        ddof=0,
        add_intercept=False,
        target=target,
    )
    j = 0 if target is None else 1
    ref = R["ppi0"]
    np.testing.assert_allclose(
        [r.estimate, r.se], [ref["est"][j], ref["se"][j]], rtol=TIGHT
    )
    assert len(r.detail) == 2


@pytest.mark.parametrize("exact", [True, False])
@pytest.mark.parametrize(
    "col, cdf, params, key",
    [
        ("x1", "normal", (0.1, 1.1), "normal"),
        ("x2", "uniform", (-0.1, 1.05), "unif"),
    ],
)
def test_ksmirnov_one_sample(d, col, cdf, params, key, exact):
    r = sp.ksmirnov(d, col, cdf=cdf, cdf_params=params, exact=exact)
    ref = R[f"ks_{key}_{str(exact).upper()}"]
    assert r.statistic == pytest.approx(ref[0], rel=TIGHT)
    assert r.pvalue == pytest.approx(ref[1], rel=1e-8)


# --------------------------------------------- statistics that are resampled
@pytest.mark.parametrize(
    "key, kw",
    [
        ("robust", {}),
        ("robust", {"vce": "robust"}),
        ("robust", {"vce": "hc1"}),
        ("nonrobust", {"vce": "nonrobust"}),
        ("cluster", {"vce": "cluster g"}),
    ],
)
def test_westfall_young_statistics(d, key, kw):
    """Only the permutations are random: the t statistics are compared."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.westfall_young(
            d, ["y", "w", "f"], "d", covariates=["x1"], n_perms=20, seed=1, **kw
        )
    np.testing.assert_allclose(r["t"], R["wy_t"][key], rtol=TIGHT)


def test_romano_wolf_cluster_statistics(d):
    kw = dict(controls=["x1"], n_boot=20, seed=1)
    a = sp.romano_wolf(d, ["y", "w", "f"], "d", vce="cluster g", **kw)
    b = sp.romano_wolf(d, ["y", "w", "f"], "d", cluster="g", **kw)
    pd.testing.assert_frame_equal(a.table, b.table)
    np.testing.assert_allclose(a.table["t"], R["wy_t"]["cluster"], rtol=TIGHT)


# ----------------------------------------------------- balance after weighting
def _tebalance_rows(tab, ref, prefix):
    for x in ("x1", "x2"):
        row = tab.loc[x]
        for ours, theirs in (("smd", "sd"), ("variance_ratio", "vr")):
            got = [row[f"{ours}_raw"], row[f"{ours}_weighted"]]
            np.testing.assert_allclose(
                got,
                ref.loc[f"{prefix}_{x}_{theirs}", ["b", "se"]],
                rtol=1e-8,
                atol=1e-9,
            )


@pytest.mark.parametrize("overid", [True, False])
@pytest.mark.parametrize("reference", [1, 2, 3])
def test_tebalance_reference_level(d, reference, overid):
    a3 = 1 + (d["z1"] > -0.4).astype(int) + (d["z1"] > 0.5).astype(int)
    r = sp.tebalance(
        d.assign(a3=a3), "a3", ["x1", "x2"], reference=reference, overid=overid
    )
    assert (r.overid is not None) == overid
    levels = {1, 2, 3} - {reference}
    assert set(r.table.index.get_level_values(0)) == levels
    for g in levels:
        _tebalance_rows(r.table.loc[g], S, f"te_a3_{reference}_{g}.a3")


@pytest.mark.parametrize("reference", [0, 1])
def test_tebalance_reference_of_a_binary_treatment(d, reference):
    dd = d.assign(b2=(d["z2"] > 0).astype(int))
    r = sp.tebalance(dd, "b2", ["x1", "x2"], reference=reference, overid=False)
    _tebalance_rows(r.table, S, f"te_b2_{reference}")


# --------------------------------------------------------------------- power
def test_power_onecorrelation_lower_tail():
    kw = dict(r0=0.4, effect_size=0.1, alternative="less")
    for n in (30, 85):
        got = sp.power_onecorrelation(n=n, **kw).power
        assert got == pytest.approx(S.loc[f"corr_less_{n}", "b"], rel=1e-10)
    assert sp.power_onecorrelation(power=0.85, **kw).n == S.loc["corr_less_N", "b"]


@pytest.mark.parametrize("sigma, key", [(0.5, ".5"), (3, "3")])
def test_power_rct_sigma(sigma, key):
    a = sp.power_rct(n=80, effect_size=1.1, sigma=sigma).power
    b = sp.power_rct(n=80, effect_size=1.1, sigma=sigma, ratio=50 / 30).power
    np.testing.assert_allclose(
        [a, b], [S.loc[f"rct_{key}", "b"], S.loc[f"rct_unequal_{key}", "b"]], rtol=1e-10
    )


# --------------------------------------------------- randomisation inference
@pytest.mark.parametrize("stat", ["ols", "ols_t"])
def test_ri_test_interact_against_refits(stat):
    """Exposure of a cluster times post: all 70 assignments refitted one by
    one by least squares."""
    import itertools

    rng = np.random.default_rng(12)
    c = np.repeat(np.arange(8), 10)
    post = np.tile([0, 1], 40)
    exposed = np.isin(c, [0, 2, 3, 6]).astype(int)
    y = 0.4 * exposed * post + 0.3 * post + rng.normal(size=80) + rng.normal(size=8)[c]
    df = pd.DataFrame({"y": y, "exposed": exposed, "post": post, "c": c})
    r = sp.ri_test(
        df,
        "y",
        "exposed",
        stat=stat,
        cluster="c",
        interact="post",
        covariates=["post"],
        n_perms=1000,
    )

    def refit(treated):
        x = np.isin(c, treated) * post
        X = np.column_stack([x, np.ones(80), post]).astype(float)
        bread = np.linalg.inv(X.T @ X)
        b = bread @ X.T @ y
        if stat == "ols":
            return b[0]
        u = X * (y - X @ b)[:, None]
        g = np.array([u[c == k].sum(0) for k in range(8)])
        V = bread @ g.T @ g @ bread * 8 / 7 * 79 / 77
        return b[0] / np.sqrt(V[0, 0])

    obs = refit([0, 2, 3, 6])
    every = np.array([refit(t) for t in itertools.combinations(range(8), 4)])
    assert r.observed == pytest.approx(obs, rel=1e-10)
    assert r.p_value == pytest.approx(np.mean(np.abs(every) >= abs(obs) - 1e-9))


# ---------------------------------------------------------- weak instruments
_IV = dict(instruments=["z1", "z2", "z3"], exog=["x1", "x2"])


@pytest.mark.parametrize(
    "ours, theirs", [("HC0", "HC0"), ("HC1", "HC1"), ("classic", "const")]
)
def test_effective_f_variances(d, ours, theirs):
    ref = R[f"feff_{theirs}"]
    assert sp.effective_f_test(d, "w", vcov=ours, **_IV)["F_eff"] == pytest.approx(
        ref, rel=TIGHT
    )
    ar = sp.anderson_rubin_test(d, "y", "w", h0=0.5, vcov=ours, **_IV)
    assert ar["effective_F"] == pytest.approx(ref, rel=TIGHT)
    # vcov= concerns the effective F only: the AR statistic stays classical
    np.testing.assert_allclose(
        [ar["ar_stat"], ar["ar_pvalue"]], R["ar_classic"], rtol=TIGHT
    )
    wr = sp.weakrobust(d, "y", "w", h0=0.5, vcov=ours, include_clr=False, **_IV)
    assert wr["effective_F"] == pytest.approx(ref, rel=TIGHT)


# ---------------------------------------------------- sensitivity to bias
_GAMMA = [1, 1.25, 1.5, 2, 3]
_ALT = {"greater": "greater", "less": "less", "twosided": "two-sided"}


def test_rosenbaum_exact_bound():
    u = np.array(R["pairs_untied"])
    r = sp.rosenbaum_gamma(u, np.zeros_like(u), gamma_grid=_GAMMA, exact=True)
    np.testing.assert_allclose(r.pvalue_upper, R["wilcox_exact"], rtol=1e-10)


@pytest.mark.parametrize("alternative", list(_ALT))
def test_rosenbaum_bounds_and_estimates(alternative):
    u = np.array(R["pairs_untied"])
    ref = R[f"senwilcox_{alternative}"]
    r = sp.rosenbaum_gamma(
        u,
        np.zeros_like(u),
        gamma_grid=_GAMMA,
        alternative=_ALT[alternative],
        estimates=True,
    )
    np.testing.assert_allclose(r.pvalue_upper, ref["p"], rtol=1e-10)
    if alternative != "twosided":
        return
    t = r.detail
    # senWilcox finds these four shifts with uniroot() at its default
    # tolerance of 1.2e-4 ...
    np.testing.assert_allclose(t[["hl_lower", "hl_upper"]], ref["est"], atol=1.3e-4)
    np.testing.assert_allclose(t[["ci_lower", "ci_upper"]], ref["ci"], atol=1.3e-4)

    # ... ours are the shifts at which the bound above crosses its target
    def p(shift, gamma, side):
        v = u - shift
        s = sp.rosenbaum_gamma(v, 0 * v, gamma_grid=[gamma], alternative=side)
        return s.pvalue_upper[0]

    for _, row in t.iterrows():
        for col, side, target in (
            ("hl_lower", "greater", 0.5),
            ("hl_upper", "less", 0.5),
            ("ci_lower", "greater", 0.025),
            ("ci_upper", "less", 0.025),
        ):
            step = 1e-8 if side == "greater" else -1e-8
            inside = p(row[col] + step, row["Gamma"], side)
            outside = p(row[col] - step, row["Gamma"], side)
            assert outside <= target <= inside, (row["Gamma"], col)


# ------------------------------------------------- options that pass a value on
def test_crosscut_directions(d):
    kw = dict(gamma=1.3)
    up = sp.crosscut_test("x1", "y", d, **kw).pvalue
    down = sp.crosscut_test("x1", "y", d, alternative="less", **kw).pvalue
    both = sp.crosscut_test("x1", "y", d, alternative="two-sided", **kw).pvalue
    np.testing.assert_allclose(
        [up, down],
        [R["crosscut_greater"]["pval"], R["crosscut_less"]["pval"]],
        rtol=TIGHT,
    )
    assert both == pytest.approx(min(1.0, 2 * min(up, down)), rel=1e-12)


@pytest.mark.parametrize(
    "measure, kw, scale",
    [
        ("RR", {}, 1.0),
        ("OR", {"rare": True}, 1.0),
        ("OR", {"rare": False}, 1.0),
        ("HR", {"rare": True}, 1.0),
        ("HR", {"rare": False}, 1.0),
        ("RR", {"true": 1.3}, 1.0),
        ("MD", {"sd": 2.0}, 2.0),
    ],
)
def test_evalue_from_result_passes_its_options(measure, kw, scale):
    """``sp.evalue`` is compared with R EValue in tests/test_evalue.py."""

    class Fit:
        estimate, se, ci = 1.8, 0.2, (1.4, 2.2)

    got = sp.evalue_from_result(Fit(), measure=measure, **kw)
    rest = {k: v for k, v in kw.items() if k != "sd"}
    want = sp.evalue(
        estimate=1.8 / scale,
        measure=measure,
        **({"se": 0.2 / scale} if scale != 1 else {"ci": (1.4, 2.2)}),
        **rest,
    )
    for k in ("evalue_estimate", "evalue_ci"):
        assert got[k] == pytest.approx(want[k], rel=1e-12)


def test_weighted_rank_power_weights_by_name():
    """``"u858"`` and ``"wilcoxon"`` are the weights (8, 5, 8) and (1, 1, 1):
    the same names are compared with ``weightedRank::wgtRank``."""
    y = np.random.default_rng(3).normal(size=(60, 3)) + np.array([0.7, 0, 0])
    for name, m in (("u858", (8, 5, 8)), ("wilcoxon", (1, 1, 1)), ("u868", (8, 6, 8))):
        a = sp.weighted_rank_power(y, [1, 2, 3], phi=name).power["power"]
        b = sp.weighted_rank_power(y, [1, 2, 3], phi=m).power["power"]
        np.testing.assert_allclose(a, b, rtol=1e-12)


def test_conley_sensitivity_of_an_iv_formula(d):
    """``method="iv"`` and ``fit_kwargs`` reach ``sp.ivreg`` unchanged."""
    dd = d.assign(lat=d["x1"], lon=d["x2"])
    f = "y ~ (w ~ z1 + z2) + x1"
    a = sp.conley_sensitivity(
        f, dd, "lat", "lon", [0.5, 1.0], method="iv", fit_kwargs={"method": "liml"}
    )
    b = sp.conley_sensitivity(
        sp.ivreg(f, data=dd, method="liml"), dd, "lat", "lon", [0.5, 1.0]
    )
    pd.testing.assert_frame_equal(a.table, b.table)


def test_ibragimov_mueller_fit_kwargs(d):
    kw = dict(cluster="bl", coef="d")
    dd = d[d["big"] == 1]
    a = sp.ibragimov_mueller(dd, "y ~ d + x1", fit_kwargs={"robust": "hc1"}, **kw)
    b = sp.ibragimov_mueller(dd, "y ~ d + x1", **kw)
    # the statistic uses the group estimates only
    assert a.estimate == pytest.approx(b.estimate, rel=1e-13)
    assert a.se == pytest.approx(b.se, rel=1e-13)
