"""Nominal, ordinal and ranking models against Stata 18 and R.

Same bytes on both sides: ``_fixtures/b7_discrete.csv`` and ``b7_rank.csv``.
Reference numbers: ``_generate_b7_discrete_Stata.do`` (mlogit, mlogtest,
hausman, suest, slogit, rologit, the SSC ``oglm`` and the STB-44 ``ocratio``)
and ``_generate_b7_discrete_R.R`` (``ordinal::clm``, ``VGAM``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
#: both sides at a converged maximum: rounding only
TIGHT = 1e-9
#: oglm and clm stop on their own tolerance (numerical derivatives / gradient
#: of 1e-11 in other units)
LOOSE = 1e-6
NOMINAL = "y ~ x1 + x2 + b"
ORDINAL = "o ~ x1 + x2 + b"
X = ["x1", "x2", "b"]
CUTS = ["/cut1", "/cut2", "/cut3"]


def _read(name):
    values, labels = {}, {}
    for line in (FIX / name).read_text(encoding="utf-8").splitlines():
        key, rest = line.split(" ", 1)
        if key.endswith(".names"):
            labels[key[:-6]] = rest.split()
        elif not key.endswith(".version"):
            values[key] = np.nan if rest.strip() in (".", "NA") else float(rest)
    return values, labels


STATA, NAMES = _read("b7_discrete_stata.txt")
R, _ = _read("b7_discrete_r.txt")


@pytest.fixture(scope="module")
def wide():
    return pd.read_csv(FIX / "b7_discrete.csv")


@pytest.fixture(scope="module")
def ranks():
    return pd.read_csv(FIX / "b7_rank.csv")


def _stata(tag, skip=()):
    at = [i for i, n in enumerate(NAMES[tag]) if not n.startswith(tuple(skip) or "\0")]
    b = np.array([STATA[f"{tag}.b{i + 1}"] for i in at])
    se = np.array([STATA[f"{tag}.se{i + 1}"] for i in at])
    return b, se, STATA[f"{tag}.ll"]


def _r(tag, n):
    return (
        np.array([R[f"{tag}.b{i + 1}"] for i in range(n)]),
        np.array([R.get(f"{tag}.se{i + 1}", np.nan) for i in range(n)]),
        R[f"{tag}.ll"],
    )


def _same(fit, ref, order=None, rtol=TIGHT, se=True, sign=1.0, ll_rtol=1e-11):
    b, s, ll = ref
    p, q = fit.params, fit.std_errors
    if order is not None:
        p, q = p[order], q[order]
    # atol: a coefficient imposed to be zero
    np.testing.assert_allclose(p.to_numpy() * sign, b, rtol=rtol, atol=1e-10)
    if se:
        np.testing.assert_allclose(q.to_numpy(), s, rtol=rtol, atol=1e-10)
    if np.isfinite(ll):
        np.testing.assert_allclose(fit.model_info["ll"], ll, rtol=ll_rtol)


# --------------------------------------------------------------- mlogtest
def test_mlogtest_regressors_and_combining_match_spost(wide):
    tests = sp.mlogtest(
        sp.mlogit(NOMINAL, data=wide, base_value=1),
        test=["wald", "lr", "combine", "lrcombine"],
    )
    for name, frame in tests.items():
        for i, row in enumerate(frame.itertuples(), start=1):
            ref = [STATA[f"mlogtest.{name}.r{i}c{c}"] for c in (1, 2, 3)]
            np.testing.assert_allclose([row.chi2, row.df, row.pvalue], ref, rtol=1e-8)


def test_iia_tests_match_stata_hausman_and_suest(wide):
    fit = sp.mlogit(NOMINAL, data=wide, base_value=1)
    tests = sp.mlogtest(fit, test=["hausman", "suest"])
    assert list(fit.iia_test) == [1, 2, 3, 4]  # the base category included
    for j in range(1, 5):
        ours = fit.iia_test[j]
        # 1e-6: the statistic inverts a nearly singular difference of two
        # covariance matrices and amplifies rounding in both
        np.testing.assert_allclose(ours["chi2"], STATA[f"hausman.chi2_{j}"], rtol=1e-6)
        assert ours["df"] == STATA[f"hausman.df_{j}"]
        assert ours["chi2"] == tests["hausman"]["chi2"][j - 1]
        row = tests["suest"].iloc[j - 1]
        # 1e-6: for outcome 1 Stata itself gives 3.81844914, 3.81844974 or
        # 3.81844987 (Hausman) with the base and the tolerance; 2-4 agree
        # to 1e-11
        np.testing.assert_allclose(row.chi2, STATA[f"suest.chi2_{j}"], rtol=1e-6)
        assert row.df == STATA[f"suest.df_{j}"]
    # outcome 2: an indefinite difference, a negative statistic, no p-value
    assert fit.iia_test[2]["chi2"] < 0 and np.isnan(fit.iia_test[2]["pvalue"])


def test_mlogtest_hausman_rank_rule():
    """Stata's hausman drops singular values below p * 1e-9 of the largest."""
    from statspai.regression._mlogit_iia import hausman_quadratic

    for p in (2, 4, 21):
        for factor, rank in ((0.99, p - 1), (1.01, p)):
            V = np.diag([3.0] * (p - 1) + [3.0 * p * 1e-9 * factor])
            assert hausman_quadratic(np.ones(p), V)[1] == rank


def test_small_hsiao_matches_smhsiao_on_its_split(wide):
    u = pd.read_csv(FIX / "b7_smhsiao_split.csv")["u"]
    res = sp.mlogtest(
        sp.mlogit(NOMINAL, data=wide, base_value=1),
        test="smhsiao",
        split=(u >= 0.5).astype(int),
    )["smhsiao"]
    for i, row in enumerate(res.itertuples(), start=1):
        ours = [row.ll_full, row.ll_omit, row.chi2, row.df, row.pvalue]
        ref = [STATA[f"mlogtest.smhsiao.r{i}c{c}"] for c in range(1, 6)]
        # 1e-7: smhsiao fits the halves at mlogit's default tolerance
        np.testing.assert_allclose(ours, ref, rtol=1e-7)


@pytest.mark.parametrize(
    "tag, kwargs",
    [
        ("cns", {}),
        ("cns_robust", {"vce": "robust"}),
        ("cns_cluster", {"cluster": "g"}),
    ],
)
def test_mlogit_cross_equation_constraints(wide, tag, kwargs):
    fit = sp.mlogit(
        NOMINAL,
        data=wide,
        base_value=1,
        constraints=["[2]x1 = [3]x1", "[4]x2 = 0", "[3]b + [4]b = 0.5"],
        **kwargs,
    )
    order = [f"[{j}]{v}" for j in (2, 3, 4) for v in X + ["_cons"]]
    _same(fit, _stata(f"mlogit.{tag}", skip=("1:",)), order)


# ----------------------------------------------------------------- slogit
@pytest.mark.parametrize(
    "tag, kwargs, fixed",
    [
        ("d1", {}, ("phi1_1",)),
        ("d1_robust", {"vce": "robust"}, ("phi1_1",)),
        ("d1_cluster", {"cluster": "g"}, ("phi1_1",)),
        ("d2", {"dimension": 2}, ("phi1_1", "phi1_2", "phi2_1", "phi2_2")),
        ("base1", {"base_value": 1}, ("phi1_2",)),
    ],
)
def test_slogit_matches_stata(wide, tag, kwargs, fixed):
    fit = sp.slogit(NOMINAL, data=wide, **kwargs)
    _same(fit, _stata(f"slogit.{tag}", skip=fixed))
    if tag == "d1":
        np.testing.assert_allclose(
            fit.model_info["wald_chi2"], STATA["slogit.d1.wald"], rtol=TIGHT
        )


# ---------------------------------------------------------------- ordinal
#: oglm models Pr(y > j) = F(x'b - cut_j), clm Pr(y <= j) = F(cut_j - x'b)
MIRROR = {"cloglog": "loglog", "loglog": "cloglog"}


@pytest.mark.parametrize("link", ["logit", "probit", "cloglog", "loglog", "cauchit"])
def test_cumulative_links_match_clm_and_oglm(wide, link):
    fit = sp.ordinal_model(ORDINAL, data=wide, link=link)
    # clm evaluates the Cauchy distribution to about 3e-6 only: at its own
    # estimates its log likelihood is -898.478919, sum(log(pcauchy ...)) is
    # -898.474847, which is what oglm and StatsPAI report
    clm_tol = 2e-5 if link == "cauchit" else LOOSE
    clm_ll = 1e-5 if link == "cauchit" else 1e-11
    _same(fit, _r(f"clm.{link}", 6), rtol=clm_tol, ll_rtol=clm_ll)
    _same(fit, _stata(f"oglm.{MIRROR.get(link, link)}"), rtol=LOOSE)
    scaled = sp.ordinal_model(ORDINAL, data=wide, link=link, scale="x2")
    _same(scaled, _r(f"clm.{link}_scale", 7), rtol=clm_tol, ll_rtol=clm_ll)


@pytest.mark.parametrize("tag, scale", [("cauchit", None), ("cauchit_scale", "x2")])
def test_clm_cauchit_is_off_the_cauchy_likelihood(wide, tag, scale):
    """With the Cauchy distribution function written out, clm's reported log
    likelihood is not the one of its estimates, and those do not maximise it;
    ours do (as do oglm's, compared above)."""
    d = wide.dropna(subset=["o"] + X)
    y = d["o"].to_numpy().astype(int)
    y = y - y.min()
    Z = d[X].to_numpy(float)

    def ll(theta):
        beta, cuts = theta[:3], np.r_[-np.inf, theta[3:6], np.inf]
        s = np.exp(theta[6] * d["x2"].to_numpy(float)) if scale else 1.0
        up, lo = (cuts[y + 1] - Z @ beta) / s, (cuts[y] - Z @ beta) / s
        return np.sum(np.log((np.arctan(up) - np.arctan(lo)) / np.pi))

    def score(theta, h=1e-5):
        step = h * np.eye(len(theta))
        return np.array([(ll(theta + e) - ll(theta - e)) / (2 * h) for e in step])

    fit = sp.ordinal_model(ORDINAL, data=wide, link="cauchit", scale=scale)
    names = X + CUTS + (["lnsigma:x2"] if scale else [])
    ours = fit.params[names].to_numpy()
    theirs, _, reported = _r(f"clm.{tag}", len(names))
    assert fit.model_info["ll"] == pytest.approx(ll(ours), rel=1e-12)
    assert abs(reported - ll(theirs)) > 1e-3
    assert ll(ours) > ll(theirs)
    assert np.max(np.abs(score(ours))) < 1e-2 * np.max(np.abs(score(theirs)))


def test_scale_equation_and_sandwich_match_oglm(wide):
    order = X + ["lnsigma:x2"] + CUTS
    fit = sp.ordinal_model(ORDINAL, data=wide, scale="x2")
    _same(fit, _stata("oglm.het_logit"), order, rtol=LOOSE)
    fit = sp.ordinal_model(ORDINAL, data=wide, scale="x2", link="cloglog", vce="robust")
    _same(fit, _stata("oglm.het_loglog_robust"), order, rtol=LOOSE)
    fit = sp.ordinal_model(ORDINAL, data=wide, link="cauchit", cluster="g")
    _same(fit, _stata("oglm.cauchit_cluster"), rtol=LOOSE)


@pytest.mark.parametrize("link", ["logit", "probit", "cloglog"])
def test_stopping_ratio_matches_the_stacked_binary_regression(wide, link):
    fit = sp.ordinal_model(ORDINAL, data=wide, model="stopping", link=link)
    b, se, ll = _stata(f"stacked.{link}")
    flip = np.r_[-np.ones(3), np.ones(3)]
    _same(fit, (b * flip, se, ll))
    # ocratio itself: cutpoints first, slopes with the other sign; its IRLS
    # stops at 1e-6 and its probit / cloglog SEs use expected information
    c = np.array([STATA[f"ocratio.{link}.b{i}"] for i in range(1, 7)])
    np.testing.assert_allclose(fit.params[CUTS], c[:3], rtol=5e-5)
    np.testing.assert_allclose(-fit.params[X], c[3:], rtol=5e-6)


def test_continuation_ratio_cloglog_matches_the_stacked_regression(wide):
    fit = sp.ordinal_model(ORDINAL, data=wide, model="continuation", link="cloglog")
    b, se, ll = _stata("stacked.go_cloglog")
    _same(fit, (b * np.r_[np.ones(3), -np.ones(3)], se, ll))


def test_sequential_and_adjacent_models_match_vgam(wide):
    order = CUTS + X
    for tag, model, flip in (
        ("cratio", "continuation", (-1, 1)),
        ("sratio", "stopping", (1, -1)),
        ("acat", "adjacent", (-1, 1)),
    ):
        sign = np.repeat(flip, 3)
        fit = sp.ordinal_model(ORDINAL, data=wide, model=model)
        # standard errors: VGAM averages the information over the cuts reached,
        # so only the adjacent model (an exponential family) can agree
        oim = tag == "acat"
        _same(fit, _r(f"vgam.{tag}", 6), order, rtol=LOOSE, se=oim, sign=sign)
        free = sp.ordinal_model(ORDINAL, data=wide, model=model, parallel=False)
        by_cut = CUTS + [f"cut{j}:{v}" for v in X for j in (1, 2, 3)]
        sign = np.r_[np.repeat(flip[0], 3), np.repeat(flip[1], 9)]
        _same(free, _r(f"vgam.{tag}_free", 12), by_cut, rtol=LOOSE, se=oim, sign=sign)
        if tag != "acat":
            fit = sp.ordinal_model(ORDINAL, data=wide, model=model, link="cloglog")
            ref = _r(f"vgam.{tag}_cloglog", 6)
            sign = np.repeat(flip, 3)
            _same(fit, ref, order, rtol=1e-8, se=False, sign=sign)
    mixed = sp.ordinal_model(ORDINAL, data=wide, model="continuation", parallel="x1")
    names = CUTS + ["x1"] + [f"cut{j}:{v}" for v in ("x2", "b") for j in (1, 2, 3)]
    sign = np.r_[-np.ones(3), np.ones(7)]
    _same(mixed, _r("vgam.cratio_x1", 10), names, rtol=LOOSE, se=False, sign=sign)


# ---------------------------------------------------------------- rologit
def test_rologit_matches_stata(ranks):
    full = sp.rologit("rank ~ a + c", data=ranks, group="id")
    _same(full, _stata("rologit.full"))
    np.testing.assert_allclose(
        full.model_info["ll_null"], STATA["rologit.full.ll0"], rtol=1e-11
    )
    for y in ("tied", "partial"):
        for ties, ours in (
            ("exactm", {"ties": "exact", "n_points": 15}),
            ("efron", {"ties": "efron"}),
            ("breslow", {"ties": "breslow"}),
        ):
            fit = sp.rologit(f"{y} ~ a + c", data=ranks, group="id", **ours)
            _same(fit, _stata(f"rologit.{y}_{ties}"))
    fit = sp.rologit("tied ~ a + c", data=ranks, group="id", reverse=True, n_points=15)
    _same(fit, _stata("rologit.tied_reverse"))
    for tag, kw in (("robust", {"vce": "robust"}), ("cluster", {"cluster": "region"})):
        fit = sp.rologit("partial ~ a + c", data=ranks, group="id", ties="efron", **kw)
        _same(fit, _stata(f"rologit.partial_{tag}"))
